/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Records retained as files, moved through registered host staging.
//!
//! [`DiskStore`] indexes the record files under one directory, accounts their
//! bytes against a limit, and evicts under the tree policy of the index: the
//! least recently used unpinned leaf is unlinked, and when every leaf is pinned
//! the least recently used single-child ancestor is compacted by truncating its
//! file at the row segment. Every byte movement goes through a [`DiskTransport`].
//! [`Staged`] streams records between GPU ids and files through a registered
//! shared slot pool, the shared transfer threads, and the disk thread, in windows of
//! at most [`WINDOW_PAGES`] pages. Outbound and caller-buffer pipelines stage at
//! most [`WINDOWS_IN_FLIGHT`] windows per record. Each device `fetch` holds at
//! most [`WINDOWS_IN_FLIGHT`] active window credits and runs plans out of order:
//! concurrent fetches reading the same record file share one open handle and
//! attach as followers to [`WINDOW_PAGES`]-aligned windows (staging raw v1–v3
//! records in shared slots or v4 packed records in shared `ReadPacked` buffers)
//! while those windows remain referenced, submitting one GPU upload per follower.
//! It also moves records between files and caller-owned host buffers retained by
//! the composite's memory tier. Submissions never block the caller (`store`,
//! `fetch`, `truncate`, and `unlink` enqueue work, and `poll` advances every
//! pipeline as free slots and queue space allow); the last user of a shared
//! segment holds its [`TransportEvent::Fetched`] event until the file close
//! settles on the disk thread so no disk read outlives the caller's index pin.

#[cfg(test)]
use crate::store::TierStore;

mod coalesce;
use coalesce::{DeviceCoalescer, SharedSegmentId};

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant, SystemTime},
};

use crate::levels::Rate;
use crate::{
    CheckpointId, Error, ExportRefusal, History, PageId, PrefixKey, Result, StateSlotId,
    index::NodeEvent,
    pool::{
        Announcer, FilePin, HostPin, IndexEntry, Releases, Tier as PoolTier, TierView,
        pins::{FileSpan, host_chain_kept},
    },
    shared::SliceSums,
};

use super::{
    CacheGeometry, HostHit, HostStore, INITIAL_STAGED_DISK_RATE, InboundTicket, JobId, Layout,
    PublishedCheckpoint, Retirement, Retiring, StoreEvent, StoreOutcome, StoreReason, StoreStats,
    Tier,
    copier::{self, Direction, PageCopier, SharedCopier},
    disk::{self, DiskThread, Operation},
    geometry::invalid,
    index::{Eviction, Index, Match, Node},
    record::{self, Header, Scanned},
    slab::{SlabPool, Slot, WINDOW_PAGES},
};

/// Active staging window credits per outbound record, host read, or device fetch.
pub const WINDOWS_IN_FLIGHT: usize = crate::shared::WINDOW_CREDITS as usize;
/// Records per direction a disk store keeps in flight. Further `store` calls
/// are skipped and further `fetch` calls refused until one completes, so GPU
/// pins and ticket ids held for the store stay bounded.
pub const RECORDS_IN_FLIGHT: usize = 8;
/// Leave room in the sharded transport's backlog for stores and fetches.
const MAINTENANCE_IN_FLIGHT: usize = crate::shard::BACKLOG / 2;
/// Consecutive `pump_all` passes with free disk-queue space before a queued
/// unlink or truncate takes one disk slot ahead of inbound restores.
const MAINTENANCE_DEFER_LIMIT: usize = 8;

/// A record file as the disk index sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskRecord {
    pub path: PathBuf,
    pub header: Header,
    /// Shard-wide packed summary across every rank holding this record (default when
    /// single-process or all ranks hold raw v3 files).
    pub shard_packed: crate::shared::packed::ShardPacked,
    /// Reserved or committed file length. Unreserved DRAM records and
    /// discarded writes consume zero disk bytes.
    pub bytes: u64,
    /// A failed record remains indexed while its children refer to it.
    failed: bool,
}

impl DiskRecord {
    pub(crate) fn is_packed(&self) -> bool {
        self.header.packed.is_some() || self.shard_packed.packed
    }

    pub(crate) fn announced_packed(&self, row: bool, raw_bytes: u64) -> Option<(u64, Vec<Vec<u8>>)> {
        let mut merged = crate::shared::packed::ShardPacked::from_header(&self.header);
        merged.merge(&self.shard_packed);
        if !merged.packed {
            return None;
        }
        let bytes = match &self.header.packed {
            Some(layout) => {
                if row {
                    layout.physical_bytes()
                } else {
                    layout.page_offset(layout.page_count())
                }
            }
            None => raw_bytes,
        };
        Some((bytes, merged.required_profiles(row)))
    }
}

/// Completion the transport reports to the disk store.
#[derive(Debug)]
pub enum TransportEvent {
    Stored {
        id: super::JobId,
        result: Result<u64>,
        header: Option<Box<Header>>,
    },
    /// A failed store changed the destination on some ranks; its prior file is unusable.
    StoreInvalidated { id: super::JobId, error: Error },
    Fetched {
        id: super::JobId,
        result: Result<u64>,
        /// Non-overlapping copier wait excluded from active transfer pricing
        /// (worker queue wait, execution-gate wait, and host poll delay).
        excluded_wait: Duration,
    },
    Truncated {
        id: super::JobId,
        result: Result<()>,
    },
    Unlinked {
        id: super::JobId,
        result: Result<()>,
    },
}

/// Moves whole records between GPU ids and record files.
pub trait DiskTransport {
    /// Stream a published GPU checkpoint into a new record file at `temporary`,
    /// renamed to `path` on completion. The record's pages are the last
    /// `header.tail_pages` entries of the checkpoint's chain.
    fn store(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        checkpoint: &PublishedCheckpoint,
        detect: bool,
    ) -> Result<()>;
    /// Persist a zero-page Endpoint link without copying recurrent state.
    fn store_empty(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
    ) -> Result<()> {
        self.staged_mut()
            .ok_or_else(|| invalid("disk transport cannot store a header-only record"))?
            .write_from(id, header, temporary, path, Vec::new(), None, None)
    }
    /// Stream the chain into the ticket's ids: for each record, the page
    /// records `first..first + count` and, for the last record, the row.
    fn fetch(
        &mut self,
        id: super::JobId,
        plan: Vec<FetchSegment>,
        ticket: &InboundTicket,
    ) -> Result<()>;
    /// Drop the row segment of a committed record.
    fn truncate(&mut self, id: super::JobId, path: PathBuf, length: u64) -> Result<()>;
    fn unlink(&mut self, id: super::JobId, path: PathBuf) -> Result<()>;
    /// Report completed jobs. `Err` means this transport can no longer report
    /// them: a job it accepted may still run, so the caller must stop rather
    /// than reuse the ids that job holds.
    fn poll(&mut self, events: &mut Vec<TransportEvent>) -> Result<()>;
    fn close(&mut self) -> Result<()>;
    fn staged(&self) -> Option<&Staged> {
        None
    }
    /// The staged transport behind this handle, for the composite store's
    /// transfers between files and its memory slots.
    fn staged_mut(&mut self) -> Option<&mut Staged> {
        None
    }
    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        Vec::new()
    }
    /// Peers whose directories must remain in agreement with this index.
    fn peer_count(&self) -> usize {
        0
    }
    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        None
    }
    fn take_shard_packed(&mut self, _id: super::JobId) -> Option<crate::shared::packed::ShardPacked> {
        None
    }
}

/// One record's contribution to a fetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchSegment {
    pub path: PathBuf,
    pub header: Header,
    pub first_page: u32,
    pub pages: u32,
    pub row: bool,
}

fn lock<'a>(
    transfers: &'a Mutex<dyn PageCopier + 'static>,
) -> MutexGuard<'a, dyn PageCopier + 'static> {
    transfers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Host addresses of one window's page and row records, with the staging
/// slots behind them when the transport allocated them.
struct Buffers {
    pages: Vec<usize>,
    row: Option<Vec<usize>>,
    slots: Option<(Vec<Slot>, Option<Vec<Slot>>)>,
}

impl Buffers {
    fn slot_count(&self) -> usize {
        self.slots
            .as_ref()
            .map_or(0, |(pages, row)| pages.len() + row.as_ref().map_or(0, Vec::len))
    }
}

/// The threads and pool every pipeline draws on, with the counters that keep
/// submissions within the queues' depths so a refusal is a failure, not backpressure.
struct Resources {
    /// Declared before `pool` so Drop joins `DiskThread` and copy threads before unmapping slabs.
    disk: DiskThread,
    transfers: SharedCopier,
    /// Shared slots for device transfers; host-buffer-only users may omit them.
    pool: Option<SlabPool>,
    /// Disk jobs submitted whose replies have not been polled.
    disk_outstanding: usize,
    next_disk: u64,
    /// Physical `disk::Job::Open` calls submitted by this transport.
    #[cfg(any(test, feature = "test-support"))]
    disk_opens: u64,
    /// Physical disk window reads submitted by this transport.
    #[cfg(any(test, feature = "test-support"))]
    disk_window_reads: u64,
    /// Logical device-fetch windows satisfied by attaching to an in-flight shared window.
    #[cfg(any(test, feature = "test-support"))]
    coalesced_windows: u64,
}

impl Resources {
    fn disk_id(&mut self) -> JobId {
        let id = JobId(self.next_disk);
        self.next_disk += 1;
        id
    }

    fn disk_space(&self) -> bool {
        self.disk_outstanding < disk::QUEUE_DEPTH
    }

    fn submit_disk(&mut self, job: disk::Job) -> Result<()> {
        self.disk.submit(job)?;
        self.disk_outstanding += 1;
        Ok(())
    }

    fn transfer_space(&self) -> bool {
        lock(&self.transfers).in_flight() < copier::QUEUE_DEPTH
    }

    fn submit_transfer(&mut self, job: copier::Job) -> Result<()> {
        lock(&self.transfers).submit(job)
    }

    fn codec_enabled(&self) -> bool {
        lock(&self.transfers).codec_profile().is_some()
    }

    /// Free slots in the shared pool; zero when this transport has no pool.
    fn free_slots(&self) -> usize {
        self.pool.as_ref().map_or(0, SlabPool::free_slots)
    }

    /// Slots for `pages` page records and, when `row`, all row pieces;
    /// `None` leaves the pool unchanged when it cannot supply all of them.
    fn allocate(&mut self, pages: usize, row: bool) -> Option<Buffers> {
        let pool = self.pool.as_mut()?;
        let needed = lock(&self.transfers).layout().record_slots(pages, row);
        let mut slots = pool.allocate(needed)?;
        let row_slots = slots.split_off(pages);
        let row = row.then_some(row_slots);
        Some(Buffers {
            pages: pool.addresses(&slots),
            row: row.as_ref().map(|slots| pool.addresses(slots)),
            slots: Some((slots, row)),
        })
    }

    fn release(&mut self, buffers: &mut Buffers) {
        if let (Some(pool), Some((pages, row))) = (self.pool.as_ref(), buffers.slots.take()) {
            pool.release(pages.into_iter().chain(row.into_iter().flatten()));
        }
    }
}

/// The store job a disk job belongs to.
#[derive(Clone, Copy)]
enum Owner {
    Outbound(JobId),
    HostInbound(JobId, usize),
    SharedSegment(SharedSegmentId),
    Truncate(JobId),
    Unlink(JobId),
}

/// Where an outbound record's bytes come from.
enum Source {
    /// GPU ids and the row's state slot, staged through the pool.
    Device {
        pages: Vec<PageId>,
        slot: StateSlotId,
        detect: bool,
    },
    /// Caller-owned registered buffers already holding every record, and their checksums if known.
    Host {
        pages: Vec<usize>,
        row: Option<Vec<usize>>,
        sums: Option<SliceSums>,
    },
    /// Already-encoded packed units residing in caller-pinned DRAM slabs.
    HostPacked {
        units: Option<Vec<crate::shared::wire::PackedUnit>>,
        spans: Vec<(usize, usize)>,
        row: bool,
    },
}

fn build_packed_write_pinned(
    disk: JobId,
    temporary: PathBuf,
    path: PathBuf,
    header: Header,
    units: Vec<crate::shared::wire::PackedUnit>,
    spans: Vec<(usize, usize)>,
    row: bool,
) -> Result<disk::Job> {
    use crate::shared::wire::{PackedOffer, packed_unit::Representation};
    let expected_bytes: usize = units
        .iter()
        .try_fold(0usize, |acc, u| {
            usize::try_from(u.stored_length)
                .ok()
                .and_then(|n| acc.checked_add(n))
        })
        .ok_or_else(|| invalid("pinned packed payload length overflow"))?;
    let actual_bytes: usize = spans.iter().map(|&(_, len)| len).sum();
    if actual_bytes != expected_bytes {
        return Err(invalid(format!(
            "pinned packed payload spans total {actual_bytes} bytes; units expect {expected_bytes}"
        )));
    }
    let ordered = units
        .windows(2)
        .all(|w| (w[0].kind, w[0].logical_index, w[0].stored_rank) <= (w[1].kind, w[1].logical_index, w[1].stored_rank));
    let any_packet = units
        .iter()
        .any(|u| u.representation == Representation::Packet as i32);
    if any_packet && ordered {
        let first_page = header
            .parent
            .map_or(0, |p| p.consumed_tokens / header.page_tokens);
        let packed_header = header.with_packed(PackedOffer { first_page, units })?;
        let metadata = packed_header.packed_metadata()?;
        return Ok(disk::Job::WritePacked {
            id: disk,
            temporary,
            path,
            header: packed_header,
            metadata,
            payloads: disk::PackedPayload::Pinned(spans),
            sync: false,
        });
    }
    // Rare fallback (all-literal or unsorted units): materialize owned buffers once
    // so `build_packed_write` can sort and emit a canonical raw v3 record.
    let mut flat = Vec::with_capacity(actual_bytes);
    for &(addr, len) in &spans {
        // SAFETY: caller pins the source slabs until the disk write completes.
        flat.extend_from_slice(unsafe { std::slice::from_raw_parts(addr as *const u8, len) });
    }
    let mut cursor = 0usize;
    let mut slots = Vec::with_capacity(units.len());
    for unit in units {
        let len = unit.stored_length as usize;
        slots.push(crate::codec_copy::CaptureSlot {
            unit,
            bytes: flat[cursor..cursor + len].to_vec(),
        });
        cursor += len;
    }
    build_packed_write(disk, temporary, path, header, slots, row)
}

fn build_packed_write(
    disk: JobId,
    temporary: PathBuf,
    path: PathBuf,
    header: Header,
    mut slots: Vec<crate::codec_copy::CaptureSlot>,
    row: bool,
) -> Result<disk::Job> {
    use crate::shared::wire::{
        PackedOffer,
        packed_unit::{Kind, Representation},
    };
    slots.sort_by_key(|s| (s.unit.kind, s.unit.logical_index, s.unit.stored_rank));
    crate::codec_copy::dedup_capture_slots(&mut slots);
    let any_packet = slots
        .iter()
        .any(|s| s.unit.representation == Representation::Packet as i32);
    if any_packet {
        let first_page = header
            .parent
            .map_or(0, |p| p.consumed_tokens / header.page_tokens);
        let units = slots.iter().map(|s| s.unit.clone()).collect();
        let packed_header = header.with_packed(PackedOffer { first_page, units })?;
        let metadata = packed_header.packed_metadata()?;
        let payloads = disk::PackedPayload::Owned(slots.into_iter().map(|s| s.bytes).collect());
        return Ok(disk::Job::WritePacked {
            id: disk,
            temporary,
            path,
            header: packed_header,
            metadata,
            payloads,
            sync: false,
        });
    }
    // All units fell back to Literal: verify each captured literal checksum before
    // emitting fresh whole-page/row raw v3 checksums so in-DRAM corruption cannot pass.
    for slot in &slots {
        if record::checksum(&slot.bytes) != slot.unit.raw_xxh3 {
            return Err(Error::carrying(crate::shared::packed::Checksum::Stored));
        }
    }
    let mut raw_header = header;
    raw_header.set_replication(Default::default())?;
    let ranks = raw_header.ranks.len();
    let tail = raw_header.tail_pages as usize;
    let (page_slots, row_slots): (Vec<_>, Vec<_>) = slots
        .into_iter()
        .partition(|s| s.unit.kind == Kind::Page as i32);
    let mut expanded_pages: Vec<Vec<u8>> = Vec::with_capacity(tail + usize::from(row));
    let mut checksums = vec![0u64; tail];
    for page in 0..tail {
        let mut by_rank: Vec<Option<&[u8]>> = vec![None; ranks];
        for slot in &page_slots {
            if slot.unit.logical_index
                == raw_header
                    .parent
                    .map_or(0, |p| p.consumed_tokens / raw_header.page_tokens)
                    + page as u64
            {
                by_rank[slot.unit.stored_rank as usize] = Some(&slot.bytes);
                for &replica in &slot.unit.replicas {
                    by_rank[replica as usize] = Some(&slot.bytes);
                }
            }
        }
        let mut page_buf = Vec::with_capacity(raw_header.page_record_bytes() as usize);
        for chunk in by_rank {
            let bytes = chunk.ok_or_else(|| invalid("missing literal rank share for page"))?;
            page_buf.extend_from_slice(bytes);
        }
        checksums[page] = record::checksum(&page_buf);
        expanded_pages.push(page_buf);
    }
    if row {
        let mut by_rank: Vec<Option<&[u8]>> = vec![None; ranks];
        for slot in &row_slots {
            by_rank[slot.unit.stored_rank as usize] = Some(&slot.bytes);
            for &replica in &slot.unit.replicas {
                by_rank[replica as usize] = Some(&slot.bytes);
            }
        }
        let mut row_buf = Vec::with_capacity(raw_header.row_record_bytes() as usize);
        for chunk in by_rank {
            let bytes = chunk.ok_or_else(|| invalid("missing literal rank share for row"))?;
            row_buf.extend_from_slice(bytes);
        }
        raw_header.row_checksum = record::checksum(&row_buf);
        expanded_pages.push(row_buf);
    } else {
        raw_header.row_checksum = 0;
    }
    let checksum_bytes = raw_header.checksum_bytes() as usize;
    let mut metadata = vec![0u8; record::HEADER_BYTES + checksum_bytes];
    metadata[..record::HEADER_BYTES].copy_from_slice(&raw_header.encode()?);
    for (slot, sum) in metadata[record::HEADER_BYTES..]
        .chunks_exact_mut(8)
        .zip(&checksums)
    {
        slot.copy_from_slice(&sum.to_le_bytes());
    }
    Ok(disk::Job::WritePacked {
        id: disk,
        temporary,
        path,
        header: raw_header,
        metadata,
        payloads: disk::PackedPayload::Owned(expanded_pages),
        sync: false,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TemporaryFile {
    Unsubmitted,
    Creating,
    Open,
    /// Never created, removed by a failed commit, or removed by an abort.
    Absent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutPhase {
    Transferring,
    Transferred,
    Writing,
}

struct OutWindow {
    index: u32,
    first: u32,
    buffers: Buffers,
    phase: OutPhase,
    pages_submitted: bool,
    row_submitted: bool,
    /// Jobs that may still touch the buffers.
    referenced: usize,
}

struct OutboundRecord {
    disk: JobId,
    header: Header,
    temporary: PathBuf,
    path: PathBuf,
    source: Source,
    packed: bool,
    captures: Vec<Arc<crate::codec_copy::CaptureWindow>>,
    windows: u32,
    next_window: u32,
    active: Vec<OutWindow>,
    written: u32,
    file: TemporaryFile,
    commit_submitted: bool,
    abort_submitted: bool,
    /// Jobs submitted for this record whose replies are awaited.
    outstanding: usize,
    committed: Option<u64>,
    /// True when a failed publish already overwrote and removed the destination path.
    invalidated: bool,
    error: Option<Error>,
}

impl OutboundRecord {
    fn new(
        disk: JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        source: Source,
        packed: bool,
    ) -> Self {
        let windows = if matches!(source, Source::HostPacked { .. }) {
            0
        } else {
            (header.tail_pages as usize).div_ceil(WINDOW_PAGES).max(1) as u32
        };
        Self {
            disk,
            header,
            temporary,
            path,
            source,
            packed,
            captures: Vec::new(),
            windows,
            next_window: 0,
            active: Vec::with_capacity(WINDOWS_IN_FLIGHT),
            written: 0,
            file: if packed {
                TemporaryFile::Absent
            } else {
                TemporaryFile::Unsubmitted
            },
            commit_submitted: false,
            abort_submitted: false,
            outstanding: 0,
            committed: None,
            invalidated: false,
            error: None,
        }
    }

    fn fail(&mut self, error: Error) {
        self.error.get_or_insert(error);
    }

    fn apply_disk(&mut self, reply: disk::Reply) {
        self.outstanding = self.outstanding.saturating_sub(1);
        match reply.operation {
            Operation::Create => match reply.result {
                Ok(()) => self.file = TemporaryFile::Open,
                Err(error) => {
                    self.file = TemporaryFile::Absent;
                    self.fail(error);
                }
            },
            Operation::WritePages | Operation::WriteRow => {
                let window = self.active.iter_mut().find(|window| {
                    if reply.operation == Operation::WritePages {
                        window.index == reply.window
                    } else {
                        window.buffers.row.is_some()
                    }
                });
                if let Some(window) = window {
                    window.referenced = window.referenced.saturating_sub(1);
                }
                if let Err(error) = reply.result {
                    self.fail(error);
                }
            }
            Operation::Commit | Operation::WritePacked => match reply.result {
                Ok(()) => {
                    if let Some(header) = reply.header {
                        self.header = header;
                    }
                    self.committed = Some(reply.bytes);
                }
                Err(error) => {
                    self.file = TemporaryFile::Absent;
                    self.invalidated |= reply.invalidated;
                    self.fail(error);
                }
            },
            Operation::Abort => self.file = TemporaryFile::Absent,
            _ => {}
        }
    }

    fn apply_transfer(&mut self, reply: copier::Reply) {
        self.outstanding = self.outstanding.saturating_sub(1);
        let Some(window) = self
            .active
            .iter_mut()
            .find(|window| window.index == reply.window)
        else {
            return;
        };
        window.referenced = window.referenced.saturating_sub(1);
        match reply.result {
            Ok(()) => window.phase = OutPhase::Transferred,
            Err(error) => self.fail(error),
        }
    }

    /// Advance as far as slots and queue space allow; `Some` when the record
    /// is finished and nothing references its buffers or its temporary file.
    fn pump(&mut self, id: JobId, resources: &mut Resources) -> Option<Result<u64>> {
        if let Some(bytes) = self.committed {
            return Some(Ok(bytes));
        }
        if self.packed {
            if self.error.is_some() {
                return self.unwind(resources);
            }
            if let Source::HostPacked { units, spans, row } = &mut self.source {
                if !self.commit_submitted && resources.disk_space() {
                    let taken_units = units.take().unwrap_or_default();
                    let taken_spans = std::mem::take(spans);
                    let has_row = *row;
                    match build_packed_write_pinned(
                        self.disk,
                        self.temporary.clone(),
                        self.path.clone(),
                        self.header.clone(),
                        taken_units,
                        taken_spans,
                        has_row,
                    )
                    .and_then(|job| resources.submit_disk(job))
                    {
                        Ok(()) => {
                            self.commit_submitted = true;
                            self.outstanding += 1;
                        }
                        Err(error) => {
                            self.fail(error);
                            return self.unwind(resources);
                        }
                    }
                }
                return None;
            }
            let mut index = 0;
            while index < self.active.len() {
                let window = &self.active[index];
                if window.phase == OutPhase::Transferred && window.referenced == 0 {
                    self.active.remove(index);
                    self.written += 1;
                } else {
                    index += 1;
                }
            }
            while self.active.len() < WINDOWS_IN_FLIGHT && self.next_window < self.windows {
                match self.start_window(id, resources) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(error) => {
                        self.fail(error);
                        return self.unwind(resources);
                    }
                }
            }
            if self.written == self.windows
                && !self.commit_submitted
                && resources.disk_space()
            {
                let mut slots = Vec::new();
                for cap in &self.captures {
                    slots.extend(cap.take_sorted());
                }
                match build_packed_write(
                    self.disk,
                    self.temporary.clone(),
                    self.path.clone(),
                    self.header.clone(),
                    slots,
                    true,
                )
                .and_then(|job| resources.submit_disk(job))
                {
                    Ok(()) => {
                        self.commit_submitted = true;
                        self.outstanding += 1;
                    }
                    Err(error) => {
                        self.fail(error);
                        return self.unwind(resources);
                    }
                }
            }
            return None;
        }
        if self.file == TemporaryFile::Unsubmitted {
            if !resources.disk_space() {
                return None;
            }
            let job = disk::Job::Create {
                id: self.disk,
                temporary: self.temporary.clone(),
                header: self.header.clone(),
                row: match &self.source {
                    Source::Host { row, .. } => row.is_some(),
                    Source::Device { .. } => true,
                    Source::HostPacked { row, .. } => *row,
                },
                sums: match &self.source {
                    Source::Host { sums, .. } => sums.clone(),
                    Source::Device { .. } | Source::HostPacked { .. } => None,
                },
                replication: match &self.source {
                    Source::Host { .. } | Source::HostPacked { .. } => {
                        Some(self.header.replication())
                    }
                    Source::Device { detect, .. } => (!detect).then_some(Default::default()),
                },
            };
            match resources.submit_disk(job) {
                Ok(()) => {
                    self.file = TemporaryFile::Creating;
                    self.outstanding += 1;
                }
                Err(error) => {
                    self.file = TemporaryFile::Absent;
                    self.fail(error);
                }
            }
        }
        if self.error.is_some() {
            return self.unwind(resources);
        }
        let mut index = 0;
        while index < self.active.len() {
            let window = &self.active[index];
            if window.phase == OutPhase::Writing && window.referenced == 0 {
                let mut window = self.active.remove(index);
                resources.release(&mut window.buffers);
                self.written += 1;
            } else {
                index += 1;
            }
        }
        while self.active.len() < WINDOWS_IN_FLIGHT && self.next_window < self.windows {
            match self.start_window(id, resources) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => {
                    self.fail(error);
                    return self.unwind(resources);
                }
            }
        }
        for index in 0..self.active.len() {
            if self.active[index].phase == OutPhase::Transferred
                && let Err(error) = self.submit_writes(index, resources)
            {
                self.fail(error);
                return self.unwind(resources);
            }
        }
        if self.written == self.windows
            && !self.commit_submitted
            && self.file == TemporaryFile::Open
            && resources.disk_space()
        {
            let job = disk::Job::Commit {
                id: self.disk,
                path: self.path.clone(),
                sync: false,
            };
            match resources.submit_disk(job) {
                Ok(()) => {
                    self.commit_submitted = true;
                    self.outstanding += 1;
                }
                Err(error) => {
                    self.fail(error);
                    return self.unwind(resources);
                }
            }
        }
        None
    }

    /// Stage the next window: allocate its slots and copy it out of the GPU,
    /// or take the caller's buffers. `Ok(false)` holds the window until slots
    /// or queue space free up.
    fn start_window(&mut self, id: JobId, resources: &mut Resources) -> Result<bool> {
        let index = self.next_window;
        let first = index as usize * WINDOW_PAGES;
        let count = (self.header.tail_pages as usize - first).min(WINDOW_PAGES);
        let last = index + 1 == self.windows;
        let (buffers, phase, referenced) = match &self.source {
            Source::Device { pages, slot, .. } if self.packed => {
                if !resources.transfer_space() {
                    return Ok(false);
                }
                let first_logical = self
                    .header
                    .parent
                    .map_or(0, |p| p.consumed_tokens / self.header.page_tokens)
                    + first as u64;
                let win = crate::codec_copy::Window::capture(first_logical);
                let capture = win.capture.clone().unwrap();
                let job = copier::Job {
                    codec: Some(win),
                    replication: Default::default(),
                    id,
                    window: index,
                    direction: Direction::Out,
                    pages: pages[first..first + count]
                        .iter()
                        .copied()
                        .map(|p| (p, 0))
                        .collect(),
                    row: last.then_some((*slot, vec![0])),
                };
                resources.submit_transfer(job)?;
                self.captures.push(capture);
                self.outstanding += 1;
                (
                    Buffers {
                        pages: Vec::new(),
                        row: None,
                        slots: None,
                    },
                    OutPhase::Transferring,
                    1,
                )
            }
            Source::Device { pages, slot, .. } => {
                if !resources.transfer_space() {
                    return Ok(false);
                }
                let Some(mut buffers) = resources.allocate(count, last) else {
                    return Ok(false);
                };
                let job = copier::Job {
                    codec: None,
                    replication: Default::default(),
                    id,
                    window: index,
                    direction: Direction::Out,
                    pages: pages[first..first + count]
                        .iter()
                        .copied()
                        .zip(buffers.pages.iter().copied())
                        .collect(),
                    row: buffers.row.clone().map(|address| (*slot, address)),
                };
                if let Err(error) = resources.submit_transfer(job) {
                    resources.release(&mut buffers);
                    return Err(error);
                }
                self.outstanding += 1;
                (buffers, OutPhase::Transferring, 1)
            }
            Source::Host { pages, row, .. } => (
                Buffers {
                    pages: pages[first..first + count].to_vec(),
                    row: row.clone().filter(|_| last),
                    slots: None,
                },
                OutPhase::Transferred,
                0,
            ),
            Source::HostPacked { .. } => unreachable!("HostPacked submits directly in pump"),
        };
        self.active.push(OutWindow {
            index,
            first: first as u32,
            buffers,
            phase,
            pages_submitted: false,
            row_submitted: false,
            referenced,
        });
        self.next_window += 1;
        Ok(true)
    }

    fn submit_writes(&mut self, index: usize, resources: &mut Resources) -> Result<()> {
        let window = &mut self.active[index];
        if !window.buffers.pages.is_empty() && !window.pages_submitted {
            if !resources.disk_space() {
                return Ok(());
            }
            resources.submit_disk(disk::Job::WritePages {
                id: self.disk,
                window: window.index,
                first: window.first,
                buffers: window.buffers.pages.clone(),
            })?;
            window.pages_submitted = true;
            window.referenced += 1;
            self.outstanding += 1;
        }
        if let Some(buffers) = window.buffers.row.clone()
            && !window.row_submitted
        {
            if !resources.disk_space() {
                return Ok(());
            }
            resources.submit_disk(disk::Job::WriteRow {
                id: self.disk,
                buffers,
            })?;
            window.row_submitted = true;
            window.referenced += 1;
            self.outstanding += 1;
        }
        if (window.buffers.pages.is_empty() || window.pages_submitted)
            && (window.buffers.row.is_none() || window.row_submitted)
        {
            window.phase = OutPhase::Writing;
        }
        Ok(())
    }

    /// Release every window no job references; once nothing is outstanding,
    /// abort the temporary file and report the failure after the abort replies.
    fn unwind(&mut self, resources: &mut Resources) -> Option<Result<u64>> {
        self.active.retain_mut(|window| {
            if window.referenced == 0 {
                resources.release(&mut window.buffers);
                false
            } else {
                true
            }
        });
        if self.outstanding > 0 || !self.active.is_empty() {
            return None;
        }
        match self.file {
            TemporaryFile::Open if !self.abort_submitted => {
                if !resources.disk_space() {
                    return None;
                }
                match resources.submit_disk(disk::Job::Abort { id: self.disk }) {
                    Ok(()) => {
                        self.abort_submitted = true;
                        self.outstanding += 1;
                        None
                    }
                    Err(_) => Some(Err(self.error.clone()?)),
                }
            }
            TemporaryFile::Absent => Some(Err(self.error.clone()?)),
            _ => None,
        }
    }
}

/// Where a private host-buffer inbound read's bytes go.
enum HostDestination {
    /// Caller-owned registered buffers.
    Slots {
        pages: Vec<usize>,
        row: Option<Vec<usize>>,
    },
    /// Contiguous packed payload for a single v4 record, handed back to the caller.
    Packed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FileState {
    Unopened,
    Opened,
    Closing,
    Closed,
}

struct Segment {
    disk: JobId,
    path: PathBuf,
    /// The indexed header the disk thread validates before reading payloads.
    expected: Header,
    state: FileState,
    /// Windows of this segment whose reads have not completed.
    reads_left: usize,
}

impl Segment {
    fn settled(&self) -> bool {
        matches!(self.state, FileState::Unopened | FileState::Closed)
    }
}

/// One window of a fetch: `count` page records from `first` of one segment,
/// landing at `offset` in the destination pages, plus the row on the last.
#[derive(Clone, Copy)]
struct WindowPlan {
    segment: usize,
    index: u32,
    first: u32,
    count: usize,
    offset: usize,
    row: bool,
}

/// Split segments of `(first page, page count, row)` into staging windows.
/// Caller-owned `read_into` keeps `align_to_window = false` so each host read packs
/// segment-relative windows without splitting an unaligned suffix into an extra job.
fn plan_windows(
    segments: impl IntoIterator<Item = (u32, usize, bool)>,
    align_to_window: bool,
) -> Vec<WindowPlan> {
    let mut plans = Vec::new();
    let mut offset = 0;
    for (segment, (first, pages, row)) in segments.into_iter().enumerate() {
        if pages == 0 {
            if row {
                plans.push(WindowPlan {
                    segment,
                    index: plans.len() as u32,
                    first,
                    count: 0,
                    offset,
                    row: true,
                });
            }
            continue;
        }
        let mut cursor = first as usize;
        let end = cursor + pages;
        let mut dst_offset = offset;
        while cursor < end {
            let limit = if align_to_window {
                ((cursor / WINDOW_PAGES) + 1) * WINDOW_PAGES
            } else {
                cursor + WINDOW_PAGES
            };
            let chunk_end = end.min(limit);
            let count = chunk_end - cursor;
            plans.push(WindowPlan {
                segment,
                index: plans.len() as u32,
                first: cursor as u32,
                count,
                offset: dst_offset,
                row: row && chunk_end == end,
            });
            cursor = chunk_end;
            dst_offset += count;
        }
        offset += pages;
    }
    plans
}

fn is_packed_content_error(error: &Error) -> bool {
    error.carried().is_some_and(|cause| {
        cause
            .downcast_ref::<crate::shared::packed::Checksum>()
            .is_some()
            || cause
                .downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::InvalidData)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostInPhase {
    Reading,
    Read,
}

struct HostWindow {
    plan: WindowPlan,
    pages: Vec<usize>,
    row: Option<Vec<usize>>,
    packed_buf: Option<Arc<Vec<u8>>>,
    phase: HostInPhase,
    pages_submitted: bool,
    row_submitted: bool,
    #[cfg(any(test, feature = "test-support"))]
    disk_read_counted: bool,
    referenced: usize,
}

/// An isolated host-buffer inbound read (`Staged::read_into` or
/// `Staged::read_into_packed`) targeting caller-owned buffers rather than the
/// shared device staging pool.
struct HostInbound {
    segments: Vec<Segment>,
    destination: HostDestination,
    plans: Vec<WindowPlan>,
    next_window: usize,
    active: Vec<HostWindow>,
    done: usize,
    outstanding: usize,
    bytes: u64,
    completed_packed: Option<(Header, Arc<Vec<u8>>)>,
    error: Option<Error>,
}

impl HostInbound {
    fn new(segments: Vec<Segment>, destination: HostDestination, plans: Vec<WindowPlan>) -> Self {
        Self {
            segments,
            destination,
            plans,
            next_window: 0,
            active: Vec::with_capacity(WINDOWS_IN_FLIGHT),
            done: 0,
            outstanding: 0,
            bytes: 0,
            completed_packed: None,
            error: None,
        }
    }

    fn fail(&mut self, error: Error) {
        self.error.get_or_insert(error);
    }

    fn apply_disk(&mut self, segment: usize, reply: disk::Reply) {
        self.outstanding = self.outstanding.saturating_sub(1);
        let Some(file) = self.segments.get_mut(segment) else {
            return;
        };
        match reply.operation {
            Operation::Open => match reply.result {
                Ok(()) => {}
                Err(error) => {
                    file.state = FileState::Closed;
                    self.fail(error.with_record_read());
                }
            },
            Operation::ReadPacked => {
                let window = self
                    .active
                    .iter_mut()
                    .find(|window| {
                        window.plan.segment == segment && window.plan.index == reply.window
                    });
                let mut finished = false;
                if let Some(window) = window {
                    window.referenced = window.referenced.saturating_sub(1);
                    window.packed_buf = reply.payload;
                    if window.phase == HostInPhase::Reading
                        && window.pages_submitted
                        && window.row_submitted
                        && window.referenced == 0
                    {
                        window.phase = HostInPhase::Read;
                        finished = true;
                    }
                }
                if finished {
                    file.reads_left = file.reads_left.saturating_sub(1);
                }
                match reply.result {
                    Ok(()) => self.bytes += reply.bytes,
                    Err(error) => self.fail(error.with_record_read()),
                }
            }
            Operation::ReadPages | Operation::ReadRow => {
                let window = self.active.iter_mut().find(|window| {
                    window.plan.segment == segment
                        && if reply.operation == Operation::ReadPages {
                            window.plan.index == reply.window
                        } else {
                            window.plan.row
                        }
                });
                let mut finished = false;
                if let Some(window) = window {
                    window.referenced = window.referenced.saturating_sub(1);
                    if window.phase == HostInPhase::Reading
                        && window.pages_submitted
                        && window.row_submitted
                        && window.referenced == 0
                    {
                        window.phase = HostInPhase::Read;
                        finished = true;
                    }
                }
                if finished {
                    file.reads_left = file.reads_left.saturating_sub(1);
                }
                match reply.result {
                    Ok(()) => self.bytes += reply.bytes,
                    Err(error) => self.fail(error.with_record_read()),
                }
            }
            Operation::Close => file.state = FileState::Closed,
            _ => {}
        }
    }

    fn pump(&mut self, resources: &mut Resources) -> Option<Result<u64>> {
        if self.error.is_some() {
            return self.unwind(resources);
        }
        let mut index = 0;
        while index < self.active.len() {
            if self.active[index].phase == HostInPhase::Read {
                let mut window = self.active.remove(index);
                if matches!(self.destination, HostDestination::Packed)
                    && let Some(buf) = window.packed_buf.take()
                {
                    let header = self.segments[window.plan.segment].expected.clone();
                    self.completed_packed = Some((header, buf));
                }
                self.done += 1;
            } else {
                index += 1;
            }
        }
        while self.active.len() < WINDOWS_IN_FLIGHT && self.next_window < self.plans.len() {
            match self.start_window(resources) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => {
                    self.fail(error);
                    return self.unwind(resources);
                }
            }
        }
        for index in 0..self.active.len() {
            if self.active[index].phase == HostInPhase::Reading
                && let Err(error) = self.submit_reads(index, resources)
            {
                self.fail(error);
                return self.unwind(resources);
            }
        }
        for segment in &mut self.segments {
            if segment.state == FileState::Opened
                && segment.reads_left == 0
                && resources.disk_space()
            {
                match resources.submit_disk(disk::Job::Close { id: segment.disk }) {
                    Ok(()) => {
                        segment.state = FileState::Closing;
                        self.outstanding += 1;
                    }
                    Err(error) => {
                        self.fail(error);
                        return self.unwind(resources);
                    }
                }
            }
        }
        if self.done == self.plans.len() && self.segments.iter().all(Segment::settled) {
            return Some(Ok(self.bytes));
        }
        None
    }

    fn start_window(&mut self, resources: &mut Resources) -> Result<bool> {
        let plan = self.plans[self.next_window];
        let segment = &mut self.segments[plan.segment];
        if segment.state == FileState::Unopened {
            if !resources.disk_space() {
                return Ok(false);
            }
            resources.submit_disk(disk::Job::Open {
                id: segment.disk,
                path: segment.path.clone(),
                expected: segment.expected.clone(),
            })?;
            #[cfg(any(test, feature = "test-support"))]
            {
                resources.disk_opens += 1;
            }
            segment.state = FileState::Opened;
            self.outstanding += 1;
        }
        let (pages, row) = if segment.expected.packed.is_some() {
            (Vec::new(), None)
        } else {
            match &self.destination {
                HostDestination::Slots { pages, row } => (
                    pages[plan.offset..plan.offset + plan.count].to_vec(),
                    if plan.row { row.clone() } else { None },
                ),
                HostDestination::Packed => (Vec::new(), None),
            }
        };
        self.active.push(HostWindow {
            plan,
            pages,
            row,
            packed_buf: None,
            phase: HostInPhase::Reading,
            pages_submitted: false,
            row_submitted: false,
            #[cfg(any(test, feature = "test-support"))]
            disk_read_counted: false,
            referenced: 0,
        });
        self.next_window += 1;
        Ok(true)
    }

    fn submit_reads(&mut self, index: usize, resources: &mut Resources) -> Result<()> {
        let window = &mut self.active[index];
        let seg = &self.segments[window.plan.segment];
        let disk = seg.disk;
        if let Some(layout) = &seg.expected.packed {
            if !window.pages_submitted {
                if !resources.disk_space() {
                    return Ok(());
                }
                let first = window.plan.first as usize;
                let count = window.plan.count;
                let start_rel = if count == 0 && window.plan.row {
                    layout.page_offset(layout.page_count())
                } else {
                    layout.page_offset(first)
                };
                let end_rel = if window.plan.row {
                    layout.physical_bytes()
                } else {
                    layout.page_offset(first + count)
                };
                let offset = seg.expected.page_segment + start_rel;
                let length = usize::try_from(end_rel - start_rel)
                    .map_err(|_| invalid("packed window length overflow"))?;
                resources.submit_disk(disk::Job::ReadPacked {
                    id: disk,
                    window: window.plan.index,
                    offset,
                    length,
                })?;
                #[cfg(any(test, feature = "test-support"))]
                if !window.disk_read_counted {
                    window.disk_read_counted = true;
                    resources.disk_window_reads += 1;
                }
                window.pages_submitted = true;
                window.row_submitted = true;
                window.referenced += 1;
                self.outstanding += 1;
            }
            return Ok(());
        }
        if !window.pages_submitted {
            if window.pages.is_empty() {
                window.pages_submitted = true;
            } else {
                if !resources.disk_space() {
                    return Ok(());
                }
                resources.submit_disk(disk::Job::ReadPages {
                    id: disk,
                    window: window.plan.index,
                    first: window.plan.first,
                    buffers: window.pages.clone(),
                    expand_replicas: true,
                })?;
                #[cfg(any(test, feature = "test-support"))]
                if !window.disk_read_counted {
                    window.disk_read_counted = true;
                    resources.disk_window_reads += 1;
                }
                window.pages_submitted = true;
                window.referenced += 1;
                self.outstanding += 1;
            }
        }
        if !window.row_submitted {
            match window.row.clone() {
                None => window.row_submitted = true,
                Some(buffers) => {
                    if !resources.disk_space() {
                        return Ok(());
                    }
                    resources.submit_disk(disk::Job::ReadRow {
                        id: disk,
                        buffers,
                        expand_replicas: true,
                    })?;
                    #[cfg(any(test, feature = "test-support"))]
                    if !window.disk_read_counted {
                        window.disk_read_counted = true;
                        resources.disk_window_reads += 1;
                    }
                    window.row_submitted = true;
                    window.referenced += 1;
                    self.outstanding += 1;
                }
            }
        }
        Ok(())
    }

    /// Wait for every referenced window reply, close every opened file, and
    /// report the failure once every reply has arrived.
    fn unwind(&mut self, resources: &mut Resources) -> Option<Result<u64>> {
        self.active.retain(|window| window.referenced > 0);
        for segment in &mut self.segments {
            if segment.state == FileState::Opened && resources.disk_space() {
                match resources.submit_disk(disk::Job::Close { id: segment.disk }) {
                    Ok(()) => {
                        segment.state = FileState::Closing;
                        self.outstanding += 1;
                    }
                    Err(_) => segment.state = FileState::Closed,
                }
            }
        }
        if self.outstanding == 0
            && self.active.is_empty()
            && self.segments.iter().all(Segment::settled)
        {
            return Some(Err(self.error.clone()?));
        }
        None
    }
}

/// The staged transport: record files move through a shared slot
/// pool and the shared transfer threads. It also moves records between files
/// and caller-owned registered buffers for the composite store.
///
/// Without a pool the transport never submits transfer jobs and never polls
/// the shared transfer threads, whose replies then belong to the memory store.
pub struct Staged {
    resources: Resources,
    outbound: HashMap<JobId, OutboundRecord>,
    host_inbound: HashMap<JobId, HostInbound>,
    device: DeviceCoalescer,
    completed_packed_reads: HashMap<JobId, (Header, Arc<Vec<u8>>)>,
    /// Disk job ids to the store job or shared segment each belongs to.
    owners: HashMap<JobId, Owner>,
    /// Truncate and unlink jobs awaiting disk queue space.
    maintenance: VecDeque<(JobId, disk::Job)>,
    /// Consecutive `pump_all` passes with disk space where queued maintenance won no slot.
    maintenance_deferred: usize,
    events: Vec<TransportEvent>,
    closed: bool,
}

impl Staged {
    pub fn new(pool: Option<SlabPool>, transfers: SharedCopier, disk: DiskThread) -> Self {
        Self {
            resources: Resources {
                disk,
                pool,
                transfers,
                disk_outstanding: 0,
                next_disk: 1,
                #[cfg(any(test, feature = "test-support"))]
                disk_opens: 0,
                #[cfg(any(test, feature = "test-support"))]
                disk_window_reads: 0,
                #[cfg(any(test, feature = "test-support"))]
                coalesced_windows: 0,
            },
            outbound: HashMap::new(),
            host_inbound: HashMap::new(),
            device: DeviceCoalescer::new(),
            completed_packed_reads: HashMap::new(),
            owners: HashMap::new(),
            maintenance: VecDeque::new(),
            maintenance_deferred: 0,
            events: Vec::new(),
            closed: false,
        }
    }

    pub fn shares_transfers(&self, transfers: &SharedCopier) -> bool {
        Arc::ptr_eq(&self.resources.transfers, transfers)
    }

    pub fn pool(&self) -> Option<&SlabPool> {
        self.resources.pool.as_ref()
    }

    /// Physical `disk::Job::Open` calls submitted by this transport.
    #[cfg(any(test, feature = "test-support"))]
    pub fn disk_opens(&self) -> u64 {
        self.resources.disk_opens
    }

    /// Physical disk window reads submitted by this transport.
    #[cfg(any(test, feature = "test-support"))]
    pub fn disk_window_reads(&self) -> u64 {
        self.resources.disk_window_reads
    }

    /// Logical device-fetch windows satisfied by attaching to an in-flight shared window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn coalesced_windows(&self) -> u64 {
        self.resources.coalesced_windows
    }

    /// Records of each direction whose pipelines have not finished.
    pub fn in_flight(&self) -> (usize, usize) {
        (
            self.outbound.len(),
            self.host_inbound.len() + self.device.in_flight(),
        )
    }

    /// Write a record whose page and row bytes already sit in caller-owned
    /// registered buffers (host addresses in record order).
    #[allow(clippy::too_many_arguments)]
    pub fn write_from(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        pages: Vec<usize>,
        row: Option<Vec<usize>>,
        sums: Option<SliceSums>,
    ) -> Result<()> {
        self.accept(id)?;
        if pages.len() != header.tail_pages as usize {
            return Err(invalid(format!(
                "record {} has {} tail pages; {} page buffers were supplied",
                record::file_name(&header.key),
                header.tail_pages,
                pages.len()
            )));
        }
        let source = Source::Host { pages, row, sums };
        self.start_outbound(id, header, temporary, path, source);
        Ok(())
    }

    /// Write an already-encoded packed record directly from caller-pinned host slab spans.
    ///
    /// # Safety
    /// The caller must keep every `(addr, len)` span in `spans` valid and immutable until the
    /// matching `TransportEvent::Stored` arrives or the transport closes.
    pub fn write_packed(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        units: Vec<crate::shared::wire::PackedUnit>,
        spans: Vec<(usize, usize)>,
        row: bool,
    ) -> Result<()> {
        self.accept(id)?;
        let source = Source::HostPacked {
            units: Some(units),
            spans,
            row,
        };
        self.start_outbound(id, header, temporary, path, source);
        Ok(())
    }

    /// Read a v4 packed record's pages (and optional row) into a contiguous host buffer.
    pub fn read_into_packed(
        &mut self,
        id: super::JobId,
        path: PathBuf,
        expected: Header,
        row: bool,
    ) -> Result<()> {
        self.accept(id)?;
        let layout = expected
            .packed
            .as_ref()
            .ok_or_else(|| invalid("read_into_packed requires a v4 packed header"))?;
        let count = layout.page_count();
        if count == 0 && !row {
            return Err(invalid(
                "a packed record read must request pages or the row",
            ));
        }
        let plan = WindowPlan {
            segment: 0,
            index: 0,
            first: 0,
            count,
            offset: 0,
            row,
        };
        let disk = self.resources.disk_id();
        self.owners.insert(disk, Owner::HostInbound(id, 0));
        let segment = Segment {
            disk,
            path,
            expected,
            state: FileState::Unopened,
            reads_left: 1,
        };
        self.host_inbound.insert(
            id,
            HostInbound::new(vec![segment], HostDestination::Packed, vec![plan]),
        );
        self.pump_host_inbound(id);
        Ok(())
    }

    pub fn take_packed_read(&mut self, id: JobId) -> Option<(Header, Arc<Vec<u8>>)> {
        self.completed_packed_reads.remove(&id)
    }

    /// Read a record's page records `first..first + buffers.len()` and row into
    /// caller-owned registered buffers.
    pub fn read_into(
        &mut self,
        id: super::JobId,
        path: PathBuf,
        expected: Header,
        first_page: u32,
        pages: Vec<usize>,
        row: Option<Vec<usize>>,
    ) -> Result<()> {
        self.accept(id)?;
        if pages.is_empty() && row.is_none() {
            return Err(invalid(
                "a record read must name page buffers or the row buffer",
            ));
        }
        let plans = plan_windows([(first_page, pages.len(), row.is_some())], false);
        let disk = self.resources.disk_id();
        self.owners.insert(disk, Owner::HostInbound(id, 0));
        let segment = Segment {
            disk,
            path,
            expected,
            state: FileState::Unopened,
            reads_left: plans.len(),
        };
        self.host_inbound.insert(
            id,
            HostInbound::new(
                vec![segment],
                HostDestination::Slots { pages, row },
                plans,
            ),
        );
        self.pump_host_inbound(id);
        Ok(())
    }

    /// Stream the GPU ids `pages` and the row in `slot` into a new record file,
    /// as `store` does for the record's pages of a published checkpoint.
    pub fn store_pages(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        pages: Vec<PageId>,
        slot: StateSlotId,
        detect: bool,
    ) -> Result<()> {
        self.accept(id)?;
        if self.resources.pool.is_none() {
            return Err(invalid(
                "the staged transport has no slot pool; records move only through caller-owned buffers",
            ));
        }
        if pages.len() != header.tail_pages as usize {
            return Err(invalid(format!(
                "record {} holds {} tail pages; {} GPU pages were supplied",
                record::file_name(&header.key),
                header.tail_pages,
                pages.len()
            )));
        }
        let source = Source::Device {
            pages,
            slot,
            detect,
        };
        self.start_outbound(id, header, temporary, path, source);
        Ok(())
    }

    fn accept(&self, id: JobId) -> Result<()> {
        if self.closed {
            return Err(invalid("the staged transport is closed"));
        }
        if self.outbound.contains_key(&id)
            || self.host_inbound.contains_key(&id)
            || self.device.contains(id)
        {
            return Err(invalid(format!(
                "disk transport job {} is already in flight",
                id.0
            )));
        }
        Ok(())
    }

    fn start_outbound(
        &mut self,
        id: JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        source: Source,
    ) {
        let packed = match &source {
            Source::HostPacked { .. } => true,
            Source::Device { pages, .. } => {
                self.resources.codec_enabled()
                    && crate::shared::packed::fits_units(pages.len(), true, header.ranks.len())
            }
            Source::Host { .. } => false,
        };
        let disk = self.resources.disk_id();
        self.owners.insert(disk, Owner::Outbound(id));
        self.outbound.insert(
            id,
            OutboundRecord::new(disk, header, temporary, path, source, packed),
        );
        self.pump_outbound(id);
    }

    fn pump_outbound(&mut self, id: JobId) {
        let Some(record) = self.outbound.get_mut(&id) else {
            return;
        };
        if let Some(result) = record.pump(id, &mut self.resources) {
            let record = self.outbound.remove(&id).unwrap();
            self.owners.remove(&record.disk);
            self.events.push(match result {
                Err(error) if record.invalidated => TransportEvent::StoreInvalidated { id, error },
                result => TransportEvent::Stored {
                    id,
                    result,
                    header: record.committed.map(|_| Box::new(record.header)),
                },
            });
        }
    }

    fn pump_host_inbound(&mut self, id: JobId) {
        let Some(record) = self.host_inbound.get_mut(&id) else {
            return;
        };
        if let Some(result) = record.pump(&mut self.resources) {
            let mut record = self.host_inbound.remove(&id).unwrap();
            for segment in &record.segments {
                self.owners.remove(&segment.disk);
            }
            if result.is_ok()
                && let Some(packed) = record.completed_packed.take()
            {
                self.completed_packed_reads.insert(id, packed);
            }
            self.events.push(TransportEvent::Fetched {
                id,
                result,
                excluded_wait: Duration::ZERO,
            });
        }
    }

    fn outbound_staged_slots(&self) -> usize {
        self.outbound
            .values()
            .flat_map(|record| record.active.iter())
            .map(|window| window.buffers.slot_count())
            .sum()
    }

    fn pump_device_inbound(&mut self) {
        let outbound_slots = self.outbound_staged_slots();
        self.device.pump(
            &mut self.resources,
            &mut self.owners,
            &mut self.events,
            outbound_slots,
        );
    }

    #[cfg(test)]
    pub(self) fn apply_device_transfer(&mut self, reply: copier::Reply) {
        self.device.apply_transfer(reply);
    }

    #[cfg(test)]
    pub(self) fn demand_builds(&self) -> u64 {
        self.device.demand_builds()
    }
    fn pump_all(&mut self) {
        if self.maintenance_deferred >= MAINTENANCE_DEFER_LIMIT
            && self.resources.disk_space()
            && let Some((disk, job)) = self.maintenance.pop_front()
        {
            self.maintenance_deferred = 0;
            if let Err(error) = self.resources.submit_disk(job) {
                self.finish_maintenance(disk, Err(error));
            }
        }
        let had_space = self.resources.disk_space();
        // Prioritize interactive inbound restores ahead of background writes and maintenance;
        // sorting `JobId`s grants scarce disk slots in deterministic FIFO admission order.
        self.pump_device_inbound();
        let mut ids: Vec<JobId> = self.host_inbound.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            self.pump_host_inbound(id);
        }
        let mut ids: Vec<JobId> = self.outbound.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            self.pump_outbound(id);
        }
        let mut drained_maintenance = false;
        while self.resources.disk_space()
            && let Some((disk, job)) = self.maintenance.pop_front()
        {
            drained_maintenance = true;
            if let Err(error) = self.resources.submit_disk(job) {
                self.finish_maintenance(disk, Err(error));
            }
        }
        if drained_maintenance || self.maintenance.is_empty() {
            self.maintenance_deferred = 0;
        } else if had_space {
            self.maintenance_deferred += 1;
        }
    }

    fn finish_maintenance(&mut self, disk: JobId, result: Result<()>) {
        match self.owners.remove(&disk) {
            Some(Owner::Truncate(id)) => self.events.push(TransportEvent::Truncated { id, result }),
            Some(Owner::Unlink(id)) => self.events.push(TransportEvent::Unlinked { id, result }),
            _ => {}
        }
    }

    fn apply_disk_replies(&mut self, replies: Vec<disk::Reply>) {
        for reply in replies {
            self.resources.disk_outstanding = self.resources.disk_outstanding.saturating_sub(1);
            match self.owners.get(&reply.id).copied() {
                Some(Owner::Outbound(id)) => {
                    if let Some(record) = self.outbound.get_mut(&id) {
                        record.apply_disk(reply);
                    }
                }
                Some(Owner::HostInbound(id, segment)) => {
                    if let Some(record) = self.host_inbound.get_mut(&id) {
                        record.apply_disk(segment, reply);
                    }
                }
                Some(Owner::SharedSegment(seg_id)) => {
                    self.device.apply_disk(seg_id, reply);
                }
                Some(Owner::Truncate(_) | Owner::Unlink(_)) => {
                    self.finish_maintenance(reply.id, reply.result);
                }
                None => {}
            }
        }
    }

    fn step_transfers(&mut self) {
        if self.resources.pool.is_some() {
            let mut replies = Vec::new();
            lock(&self.resources.transfers).poll(&mut replies);
            for reply in replies {
                match reply.direction {
                    Direction::Out => {
                        if let Some(record) = self.outbound.get_mut(&reply.id) {
                            record.apply_transfer(reply);
                        }
                    }
                    Direction::In => {
                        self.device.apply_transfer(reply);
                    }
                }
            }
        }
    }

    /// True when any transfer-thread job is active, so blocking solely on the
    /// disk thread could delay observing transfer completions.
    fn has_active_transfers(&self) -> bool {
        self.device.busy()
            || self.outbound.values().any(|record| {
                record
                    .active
                    .iter()
                    .any(|window| window.phase == OutPhase::Transferring)
            })
    }

    /// Block up to `timeout` for at least one disk reply, apply it, and pump
    /// every pipeline. Returns `true` when this call either produced progress
    /// (including queued events when `return_if_events_queued` is true) or
    /// actually blocked for `timeout`; returns `false` when it could not wait
    /// (closed, active transfers, idle/disconnected worker, or zero timeout) so
    /// callers can fall back to bounded polling sleep without busy-spinning.
    fn wait_disk_reply_inner(&mut self, timeout: Duration, return_if_events_queued: bool) -> bool {
        if self.closed || self.has_active_transfers() {
            return false;
        }
        if return_if_events_queued && !self.events.is_empty() {
            return true;
        }
        let mut replies = Vec::new();
        match self.resources.disk.wait_reply(timeout, &mut replies) {
            disk::WaitStatus::Replied => {
                self.apply_disk_replies(replies);
                self.step_transfers();
                self.pump_all();
                true
            }
            disk::WaitStatus::TimedOut => true,
            disk::WaitStatus::Unavailable => false,
        }
    }

    /// Block up to `timeout` for at least one disk reply, apply it, and pump
    /// every pipeline. Returns `false` when callers must fall back to a bounded
    /// sleep instead of looping immediately.
    pub fn wait_disk_reply(&mut self, timeout: Duration) -> bool {
        self.wait_disk_reply_inner(timeout, true)
    }

    /// Absorb every reply and advance every pipeline.
    fn step(&mut self) {
        let mut replies = Vec::new();
        self.resources.disk.poll(&mut replies);
        self.apply_disk_replies(replies);
        self.step_transfers();
        self.pump_all();
    }

    fn busy(&self) -> bool {
        !self.outbound.is_empty()
            || !self.host_inbound.is_empty()
            || self.device.busy()
            || !self.owners.is_empty()
    }
}

impl DiskTransport for Staged {
    fn staged(&self) -> Option<&Staged> {
        Some(self)
    }

    fn store(
        &mut self,
        id: super::JobId,
        header: Header,
        temporary: PathBuf,
        path: PathBuf,
        checkpoint: &PublishedCheckpoint,
        detect: bool,
    ) -> Result<()> {
        let tail = header.tail_pages as usize;
        let chain = checkpoint.chain_pages.len();
        if tail > chain {
            return Err(invalid(format!(
                "record {} holds {tail} tail pages but the published chain has only {chain}",
                record::file_name(&header.key)
            )));
        }
        self.store_pages(
            id,
            header,
            temporary,
            path,
            checkpoint.chain_pages[chain - tail..].to_vec(),
            checkpoint.slot,
            detect,
        )
    }

    fn fetch(
        &mut self,
        id: super::JobId,
        plan: Vec<FetchSegment>,
        ticket: &InboundTicket,
    ) -> Result<()> {
        self.accept(id)?;
        let Some(pool) = &self.resources.pool else {
            return Err(invalid(
                "the staged transport has no slot pool; records move only through caller-owned buffers",
            ));
        };
        // Reads can be queued before Open replies. Check the entire chain
        // before attaching any segment or reserving destinations for raw I/O.
        {
            let transfers = lock(&self.resources.transfers);
            let layout = transfers.layout();
            for segment in &plan {
                let header = &segment.header;
                if header.packed.is_some() {
                    continue;
                }
                if pool.page_bytes() as u64 != layout.page_record_bytes {
                    return Err(invalid(
                        "slot sizes disagree with the transfer record layout",
                    ));
                }
                if header.page_tokens != layout.page_tokens
                    || header.ranks.len() != layout.ranks.len()
                    || header.ranks.iter().zip(&layout.ranks).any(|(sizes, rank)| {
                        sizes.planes != rank.plane_bytes || sizes.row_bytes != rank.row_bytes
                    })
                {
                    return Err(invalid(
                        "raw fetch geometry disagrees with the transfer layout",
                    ));
                }
            }
        }
        self.device.start_fetch(id, plan, ticket)?;
        self.pump_device_inbound();
        Ok(())
    }

    fn truncate(&mut self, id: super::JobId, path: PathBuf, length: u64) -> Result<()> {
        if self.closed {
            return Err(invalid("the staged transport is closed"));
        }
        let disk = self.resources.disk_id();
        self.owners.insert(disk, Owner::Truncate(id));
        self.maintenance.push_back((
            disk,
            disk::Job::Truncate {
                id: disk,
                path,
                length,
            },
        ));
        Ok(())
    }

    fn unlink(&mut self, id: super::JobId, path: PathBuf) -> Result<()> {
        if self.closed {
            return Err(invalid("the staged transport is closed"));
        }
        let disk = self.resources.disk_id();
        self.owners.insert(disk, Owner::Unlink(id));
        self.maintenance
            .push_back((disk, disk::Job::Unlink { id: disk, path }));
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<TransportEvent>) -> Result<()> {
        if !self.closed {
            self.step();
        }
        events.append(&mut self.events);
        Ok(())
    }

    /// Finish outstanding pipelines within [`copier::CLOSE_TIMEOUT`], then
    /// stop the disk thread and, when this transport owns the slot pool,
    /// the transfer threads. Completions reached before the deadline remain
    /// available through `poll`.
    fn close(&mut self) -> Result<()> {
        let deadline = Instant::now() + copier::CLOSE_TIMEOUT;
        loop {
            self.step();
            if !self.busy() {
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let waited = self.wait_disk_reply_inner(
                remaining.min(crate::store::DRAIN_WAIT_CAP),
                false,
            );
            if !waited {
                std::thread::sleep(remaining.min(Duration::from_millis(1)));
            }
        }
        self.closed = true;
        let maintenance_jobs = self
            .owners
            .values()
            .filter(|owner| matches!(owner, Owner::Truncate(_) | Owner::Unlink(_)))
            .count();
        let store_jobs = self.outbound.len()
            + self.host_inbound.len()
            + self.device.in_flight()
            + maintenance_jobs;
        let abandoned_jobs = store_jobs
            .max(self.owners.len())
            .max(self.maintenance.len());
        let leaked_shared = self.device.leaked_shared();
        let disk = self.resources.disk.close();
        let transfers = match self.resources.pool {
            Some(_) => lock(&self.resources.transfers).close(),
            None => Ok(()),
        };
        if (disk.is_err() || transfers.is_err())
            && let Some(pool) = &self.resources.pool
        {
            pool.leak();
        }
        if transfers.is_err() {
            self.device.forget_referenced_packed();
        }
        disk.and(transfers)?;
        if abandoned_jobs > 0 {
            return Err(invalid(format!(
                "{abandoned_jobs} disk transport jobs did not complete within {:?}",
                copier::CLOSE_TIMEOUT
            )));
        }
        if leaked_shared > 0 {
            return Err(invalid(format!(
                "{leaked_shared} shared staging entries remained after close within {:?}",
                copier::CLOSE_TIMEOUT
            )));
        }
        Ok(())
    }

    fn staged_mut(&mut self) -> Option<&mut Staged> {
        Some(self)
    }

    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        lock(&self.resources.transfers).codec_receive_profiles()
    }

    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        lock(&self.resources.transfers).decode_counters()
    }
}

struct Outbound {
    checkpoint: CheckpointId,
    key: PrefixKey,
    started: Instant,
}

struct Inbound {
    key: PrefixKey,
    nodes: Vec<PrefixKey>,
    /// Nodes whose record files contribute at least one page or row.
    read_nodes: Vec<PrefixKey>,
    /// Logical checkpoint bytes matching [`HostHit::bytes`], observed over
    /// end-to-end fetch wall time so `worth_fetching` prices raw and v4 packed
    /// restores in the same units as `HostHit::estimated_seconds`.
    logical_bytes: u64,
    /// Tokens the restore saves over prefill.
    tokens: u64,
    started: Instant,
    /// True when the restore fetches at least one KV page; row-only restores
    /// do not train the bulk NVMe `inbound_rate` estimator.
    has_pages: bool,
    /// True when an in-flight restore already read a shared segment at
    /// submission time; followers may ride pre-existing staged windows, so they
    /// skip `inbound_rate.started()` and observe `inbound_rate` only downward
    /// (when slower than the current estimate).
    rode_preexisting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairedUnlink {
    /// Record is still indexed; no unlink has been submitted for it.
    None,
    /// Record was removed before truncate finished; unlink job is still in flight.
    Pending(JobId),
    /// Paired unlink succeeded, removing the file regardless of truncate outcome.
    Succeeded,
    /// Paired unlink failed; file survived, so a failed truncate must also charge its row bytes.
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReclaimKind {
    Truncate {
        unlink: PairedUnlink,
    },
    Unlink {
        truncate: Option<JobId>,
        /// Row bytes carried over when a paired truncate already failed before this unlink settled.
        failed_truncate_bytes: u64,
    },
}

/// Bytes charged until the unlink or truncate succeeds.
struct Reclaim {
    key: PrefixKey,
    kind: ReclaimKind,
    bytes: u64,
}

/// Prior state saved before an in-place replacement write overwrites an indexed record.
struct Replacement {
    location: DiskRecord,
    row: bool,
}

/// Recency-bounded reclamation window active only during
/// `CompositeStore::drain_on_shutdown`.
///
/// Only committed records strictly older than `cutoff_accessed` and absent from
/// `protected` (drain-generation writes) may be row-thinned or evicted to make
/// room for a warmer incoming DRAM record.
#[derive(Default)]
pub(crate) struct DrainEviction {
    pub(crate) cutoff_accessed: u64,
    pub(crate) protected: HashSet<PrefixKey>,
}

pub struct DiskStore {
    index: Index<DiskRecord>,
    identity: [u8; 32],
    fingerprint: [u8; 16],
    limit: u64,
    budget: Option<Arc<super::input::DiskBudget>>,
    used: u64,
    committed_records: usize,
    committed_bytes: u64,
    reserved_records: usize,
    reserved_bytes: u64,
    transport: Box<dyn DiskTransport>,
    stats: StoreStats,
    next_job: u64,
    geometry: Vec<CacheGeometry>,
    layout: Layout,
    outbound: HashMap<JobId, Outbound>,
    inbound: HashMap<JobId, Inbound>,
    /// Unlink and truncate jobs whose replies are awaited.
    maintenance: HashMap<JobId, Reclaim>,
    /// Count of in-flight maintenance jobs per prefix key for O(1) pending-reclaim lookups.
    pending_reclaims: HashMap<PrefixKey, usize>,
    /// Monotonic counter incremented whenever `pending_reclaims` changes.
    reclaim_epoch: u64,
    replacements: HashMap<PrefixKey, Replacement>,
    /// Keys whose files were unlinked since the last `take_evicted`.
    evicted: Vec<PrefixKey>,
    outbound_rate: Rate,
    inbound_rate: Rate,
    active_inbound_rate: Rate,
    announce: Option<Announce>,
    /// Eviction hands records to the pool's manager instead of unlinking them.
    spill: bool,
    pub(crate) preserve_committed: bool,
    pub(crate) drain_eviction: Option<DrainEviction>,
    /// Records chosen for the manager and not yet taken by the pool store.
    retiring: Vec<Retiring>,
    /// Records held in place until their move ends, with the bytes freed when
    /// they go.
    held: HashMap<PrefixKey, u64>,
    /// Records whose moves ended and that leave once nothing reads them.
    finishing: Vec<PrefixKey>,
    largest: u64,
    maintenance_progress: u64,
    /// Parked spills and streamed captures write to the same filesystem.
    pub(crate) retry_after: Option<Instant>,
    #[cfg(test)]
    pub(crate) test_now: Option<Instant>,
    /// Committed children made these parents eligible for row truncation.
    thinning: HashSet<PrefixKey>,
    /// Pool spill destination level and measured restore rate when attached to a pool.
    pool_spill_policy: Option<crate::store::PoolSpillPolicy>,
    pub directory_lock: record::DirectoryLock,
}

/// What a disk store keeps to announce its records and serve them as exports.
struct Announce {
    view: TierView,
    releases: Releases,
}

/// Uncompressed logical chain bytes restored from the pool when starting at zero
/// resident tokens, matching pool admission's byte-rate denominator.
fn disk_pool_chain_bytes_for_node(layout: &Layout, node: &Node<DiskRecord>) -> u64 {
    let pages = node.key.consumed_tokens / layout.page_tokens;
    layout.record_bytes_for(pages, node.row)
}

fn disk_pool_eligible_node(
    layout: &Layout,
    policy: Option<crate::store::PoolSpillPolicy>,
    index: &Index<DiskRecord>,
    node: &Node<DiskRecord>,
) -> bool {
    if policy.is_none() {
        return true;
    }
    let mut ancestors = Vec::new();
    let mut cursor = node.parent;
    while let Some(anc_key) = cursor {
        let Some(anc) = index.node(&anc_key) else {
            break;
        };
        ancestors.push(anc);
        cursor = anc.parent;
    }
    let mut covered_pages = 0u64;
    let mut has_row_ancestor = false;
    for anc in ancestors.into_iter().rev() {
        has_row_ancestor |= anc.row;
        if !has_row_ancestor {
            continue;
        }
        let anc_pages = anc.key.consumed_tokens / layout.page_tokens;
        let anc_eligible = policy.is_none_or(|p| {
            p.standalone_profitable(
                disk_pool_chain_bytes_for_node(layout, anc),
                anc.prefill_saved_ns,
            )
        }) || (anc.children() >= 2
            && crate::store::fork_dedup_profitable(
                anc_pages.saturating_sub(covered_pages),
                anc.children(),
                layout.page_record_bytes,
                layout.row_record_bytes,
            ));
        if anc_eligible {
            covered_pages = anc_pages;
        }
    }
    has_row_ancestor |= node.row;
    if !has_row_ancestor {
        return false;
    }
    if policy.is_none_or(|p| {
        p.standalone_profitable(
            disk_pool_chain_bytes_for_node(layout, node),
            node.prefill_saved_ns,
        )
    }) {
        return true;
    }
    if node.children() < 2 {
        return false;
    }
    let marginal_pages =
        (node.key.consumed_tokens / layout.page_tokens).saturating_sub(covered_pages);
    crate::store::fork_dedup_profitable(
        marginal_pages,
        node.children(),
        layout.page_record_bytes,
        layout.row_record_bytes,
    )
}

/// The layout fingerprint omits codec fields. Keep readable records in parent-first order
/// and leave the rest in the tail for local cleanup or the all-rank agreement.
pub(crate) fn readable_records(
    scanned: &mut [Scanned],
    receive_profiles: impl FnOnce() -> Vec<[u8; 32]>,
) -> &[Scanned] {
    let caps =
        std::cell::LazyCell::new(|| crate::codec_copy::reader_caps_many(&receive_profiles()));
    let mut kept = 0;
    for i in 0..scanned.len() {
        let record = &scanned[i];
        if let Some(layout) = &record.header.packed
            && !layout.permits(&caps, record.row)
        {
            continue;
        }
        if i != kept {
            scanned.swap(i, kept);
        }
        kept += 1;
    }
    &scanned[..kept]
}

impl DiskStore {
    /// Compare in-place recovery with the explicit profile lists used for pool holdings.
    #[cfg(all(test, feature = "codec"))]
    fn assert_recovery_matches_profile_lists(scanned: &[Scanned], receive_profiles: Vec<[u8; 32]>) {
        let can_read = |record: &Scanned| match &record.header.packed {
            None => true,
            Some(layout) => {
                !receive_profiles.is_empty()
                    && layout
                        .required_profiles(record.row)
                        .iter()
                        .all(|p| receive_profiles.iter().any(|r| r.as_slice() == p.as_slice()))
            }
        };
        let expected: Vec<_> = scanned.iter().filter(|r| can_read(r)).collect();
        let mut records = scanned.to_vec();
        let readable = readable_records(&mut records, || receive_profiles);
        assert!(readable.iter().eq(expected));
    }

    /// Index a locked directory in parent-first scan order, with oldest files coldest.
    /// Local recovery removes unreadable branches. A mirrored directory must instead
    /// honor the agreement with its peers or fail to open.
    pub fn new(
        directory_lock: record::DirectoryLock,
        identity: [u8; 32],
        fingerprint: [u8; 16],
        limit: u64,
        geometry: Vec<CacheGeometry>,
        mut scanned: Vec<Scanned>,
        mut transport: Box<dyn DiskTransport>,
    ) -> Result<Self> {
        let layout = Layout::new(&geometry)?;
        let kept = readable_records(&mut scanned, || transport.codec_receive_profiles()).len();
        if kept != scanned.len() {
            if transport.peer_count() != 0 {
                // A local unlink after agreement would strand every peer's copy and charge.
                transport.close()?;
                return Err(invalid(format!(
                    "rank zero's disk copier cannot read agreed checkpoint {}",
                    scanned[kept].path.display()
                )));
            }
            for record in scanned.drain(kept..) {
                record::remove(&record.path)?;
            }
            scanned = record::remove_orphans(scanned)?;
        }
        let mut index = Index::new(layout.page_tokens);
        let mut used = 0u64;
        for record in &scanned {
            index.insert(
                record.header.key,
                record.header.parent,
                record.header.bucket,
                record.header.tail_pages as usize,
                record.row,
                true,
                DiskRecord {
                    path: record.path.clone(),
                    shard_packed: crate::shared::packed::ShardPacked::from_header(&record.header),
                    header: record.header.clone(),
                    bytes: record.bytes,
                    failed: false,
                },
            )?;
            used += record.bytes;
        }
        let mut by_age: Vec<&Scanned> = scanned.iter().collect();
        by_age.sort_by_key(|record| (record.modified, record.header.key.consumed_tokens));
        for (tick, record) in by_age.into_iter().enumerate() {
            index.access_at(&record.header.key, tick as u64 + 1);
            let node = index.node_mut(&record.header.key).unwrap();
            node.last_used = record.modified;
        }
        Ok(Self {
            index,
            identity,
            fingerprint,
            limit,
            budget: None,
            used,
            committed_records: scanned.len(),
            committed_bytes: used,
            reserved_records: 0,
            reserved_bytes: 0,
            transport,
            stats: StoreStats::default(),
            next_job: 1,
            geometry,
            layout,
            outbound: HashMap::new(),
            inbound: HashMap::new(),
            maintenance: HashMap::new(),
            pending_reclaims: HashMap::new(),
            reclaim_epoch: 0,
            replacements: HashMap::new(),
            evicted: Vec::new(),
            outbound_rate: Rate::new(INITIAL_STAGED_DISK_RATE),
            inbound_rate: Rate::new(INITIAL_STAGED_DISK_RATE),
            active_inbound_rate: Rate::new(INITIAL_STAGED_DISK_RATE),
            announce: None,
            spill: false,
            preserve_committed: false,
            drain_eviction: None,
            retiring: Vec::new(),
            held: HashMap::new(),
            finishing: Vec::new(),
            largest: scanned.iter().map(|r| r.bytes).max().unwrap_or(0),
            maintenance_progress: 0,
            retry_after: None,
            #[cfg(test)]
            test_now: None,
            thinning: scanned.iter().filter_map(|r| r.header.parent).collect(),
            pool_spill_policy: None,
            directory_lock,
        })
    }

    /// Announce this store's records through `announcer` and serve them as
    /// exports. Recovered holdings are announced before this returns.
    pub fn announce_records(&mut self, announcer: Announcer) {
        if self.announce.is_some() {
            return;
        }
        let view = TierView::new(announcer, PoolTier::Nvme, &self.layout);
        self.index.observe(view.sink());
        view.sink()
            .lock()
            .unwrap()
            .extend(self.index.ready_notices());
        self.announce = Some(Announce {
            view,
            releases: Releases::default(),
        });
        self.flush_announcements();
    }

    /// Merge shard-wide packed summaries gathered during multi-process startup agreement
    /// onto scanned records before pool announcements begin.
    pub fn set_shard_packed(
        &mut self,
        packed: HashMap<PrefixKey, crate::shared::packed::ShardPacked>,
    ) {
        for (key, summary) in packed {
            if summary.packed
                && let Some(node) = self.index.node_mut(&key)
            {
                node.location.shard_packed.merge(&summary);
            }
        }
    }

    pub(crate) fn take_shard_packed(
        &mut self,
        id: JobId,
    ) -> Option<crate::shared::packed::ShardPacked> {
        self.transport.take_shard_packed(id)
    }

    /// What this tier announced for a complete record, as the next tier below
    /// memory: the entry a record spilled here is announced as.
    pub fn announced_entry(&self, key: &PrefixKey) -> Option<IndexEntry> {
        let node = self.index.node(key).filter(|node| node.ready)?;
        if !self.announce.as_ref()?.view.contains(key) {
            return None;
        }
        let raw_bytes = node.tail_pages as u64 * self.layout.page_record_bytes
            + if node.row {
                self.layout.row_record_bytes
            } else {
                0
            };
        let (bytes, packed, required_profiles) =
            match node.location.announced_packed(node.row, raw_bytes) {
                Some((bytes, profiles)) => (bytes, true, profiles),
                None => (raw_bytes, false, Vec::new()),
            };
        Some(IndexEntry {
            key: *key,
            parent: node.parent,
            bucket: node.bucket,
            tail_pages: node.tail_pages as u32,
            row: node.row,
            tier: PoolTier::Nvme,
            bytes,
            packed,
            required_profiles,
        })
    }

    /// Release finished exports' pins and announce what changed.
    pub fn flush_announcements(&mut self) {
        let Some(a) = self.announce.as_mut() else {
            return;
        };
        for key in a.releases.drain() {
            if self.index.unpin(&key).is_ok()
                && self.index.node(&key).is_none_or(|node| !node.pinned())
            {
                self.stats.progress += 1;
            }
        }
        for notice in a.view.drain() {
            match notice.event {
                NodeEvent::Ready | NodeEvent::RowDropped => {
                    if let Some(node) = self
                        .index
                        .node(&notice.key)
                        .filter(|n| !n.location.header.replicated())
                    {
                        let raw_bytes = node.tail_pages as u64 * self.layout.page_record_bytes
                            + if notice.row {
                                self.layout.row_record_bytes
                            } else {
                                0
                            };
                        let packed = node.location.announced_packed(notice.row, raw_bytes);
                        a.view.announce_packed(&notice, notice.parent, packed);
                    }
                }
                NodeEvent::Gone => a.view.retire(&notice.key),
            }
        }
        let _ = self.finish_retired();
    }

    /// Pin the chain of complete record files ending at `key` for an export
    /// from `begin_tokens`. The files' own checksums are what is served.
    pub fn pin_export_files(
        &mut self,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        let Some(a) = self.announce.as_ref() else {
            return Err(ExportRefusal::NotFound);
        };
        if !a.view.contains(&key) {
            return Err(ExportRefusal::NotFound);
        }
        let page_tokens = self.layout.page_tokens;
        let start_page = begin_tokens / page_tokens;
        let mut keys = Vec::new();
        let mut nodes = Vec::new();
        let mut spans = Vec::new();
        let mut cursor = key;
        loop {
            let node = self
                .index
                .node(&cursor)
                .filter(|node| node.ready)
                .ok_or(ExportRefusal::ChainGap)?;
            if !a.view.contains(&cursor) {
                return Err(ExportRefusal::ChainGap);
            }
            if want_row && cursor == key && !node.row {
                return Err(ExportRefusal::ChainGap);
            }
            keys.push(cursor);
            nodes.push((cursor, node.tail_pages));
            spans.push(FileSpan::new(
                node.location.path.clone(),
                node.location.header.clone(),
            ));
            let start =
                (cursor.consumed_tokens / page_tokens).saturating_sub(node.tail_pages as u64);
            if start <= start_page {
                break;
            }
            cursor = node.parent.ok_or(ExportRefusal::ChainGap)?;
        }
        keys.reverse();
        nodes.reverse();
        spans.reverse();
        let (chain, kept) = host_chain_kept(page_tokens, begin_tokens, want_row, &nodes);
        if chain.total_pages != (key.consumed_tokens / page_tokens).saturating_sub(start_page) {
            return Err(ExportRefusal::ChainGap);
        }
        // Windows name records by their place in the chain, which leaves out nodes with no page.
        let mut spans: Vec<Option<FileSpan>> = spans.into_iter().map(Some).collect();
        let spans: Vec<FileSpan> = kept.iter().filter_map(|&i| spans[i].take()).collect();
        for (position, key) in keys.iter().enumerate() {
            if self.index.pin(key).is_err() {
                for pinned in &keys[..position] {
                    let _ = self.index.unpin(pinned);
                }
                return Err(ExportRefusal::NotFound);
            }
        }
        Ok(Box::new(FilePin {
            chain,
            spans,
            page_bytes: self.layout.page_record_bytes,
            row_bytes: self.layout.row_record_bytes,
            keys,
            releases: a.releases.clone(),
        }))
    }

    pub fn share_budget(&mut self, budget: Arc<super::input::DiskBudget>) {
        budget.set_checkpoint(self.used);
        self.budget = Some(budget);
    }

    fn reclaim_inputs(&mut self) {
        let pressure = self.budget.as_ref().map_or(0, |b| b.checkpoint_pressure());
        if pressure != 0 {
            let _ = self.make_room_inner(pressure, false);
        }
    }

    fn sync_budget(&self) {
        if let Some(budget) = &self.budget {
            budget.set_checkpoint(self.used.saturating_add(self.pending_bytes()));
        }
    }

    #[cfg(test)]
    pub(crate) fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    pub fn index(&self) -> &Index<DiskRecord> {
        &self.index
    }

    pub fn index_mut(&mut self) -> &mut Index<DiskRecord> {
        &mut self.index
    }

    pub fn directory(&self) -> &Path {
        self.directory_lock.path()
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn geometry(&self) -> &[CacheGeometry] {
        &self.geometry
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn transport_mut(&mut self) -> &mut dyn DiskTransport {
        self.transport.as_mut()
    }

    /// Wait up to `timeout` for at least one disk reply on the staged transport.
    pub(crate) fn wait_disk_reply(&mut self, timeout: Duration) -> bool {
        self.transport
            .staged_mut()
            .is_some_and(|staged| staged.wait_disk_reply(timeout))
    }

    pub fn pending_store_key(&self, id: JobId) -> Option<PrefixKey> {
        self.outbound.get(&id).map(|job| job.key)
    }

    fn insert_maintenance(&mut self, id: JobId, reclaim: Reclaim) {
        let key = reclaim.key;
        let replaced = self.maintenance.insert(id, reclaim);
        debug_assert!(replaced.is_none());
        let entry = self.pending_reclaims.entry(key).or_insert(0);
        if *entry == 0 {
            self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        }
        *entry += 1;
    }

    fn remove_maintenance(&mut self, id: &JobId) -> Option<Reclaim> {
        let reclaim = self.maintenance.remove(id)?;
        let count = self.pending_reclaims.get_mut(&reclaim.key);
        debug_assert!(
            count.is_some(),
            "pending_reclaims missing key for removed maintenance job"
        );
        if let Some(count) = count {
            *count -= 1;
            if *count == 0 {
                self.pending_reclaims.remove(&reclaim.key);
                self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
            }
        }
        Some(reclaim)
    }

    pub(crate) fn has_pending_reclaim(&self, key: PrefixKey) -> bool {
        self.pending_reclaims.contains_key(&key)
    }

    pub(crate) fn reclaim_epoch(&self) -> u64 {
        self.reclaim_epoch
    }

    fn retry_now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = self.test_now {
            return now;
        }
        Instant::now()
    }

    pub(crate) fn back_off_writes(&mut self) {
        self.retry_after = Some(self.retry_now() + Duration::from_millis(50));
    }

    /// Wake deferred publications even if no other store work remains in flight.
    pub(crate) fn poll_write_backoff(&mut self) -> bool {
        if self.retry_after.is_some_and(|at| self.retry_now() >= at) {
            self.retry_after = None;
            self.stats.progress += 1;
            return true;
        }
        false
    }

    /// Monotonic progress counter (local + shared budget) without running
    /// debug-only `stats()` accounting scans.
    pub(crate) fn progress(&self) -> u64 {
        self.stats.progress
            + self.budget.as_ref().map_or(0, |budget| budget.progress())
    }

    /// Release an external pin on a disk record and advance `stats.progress`
    /// once its pin count reaches zero so deferred spill/reservation retries
    /// reconsider newly evictable disk space without waking on non-final unpins.
    pub(crate) fn unpin_record(&mut self, key: &PrefixKey) -> Result<()> {
        self.index.unpin(key)?;
        if self.index.node(key).is_none_or(|node| !node.pinned()) {
            self.stats.progress += 1;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn inject_pending_reclaim_for_test(&mut self, key: PrefixKey) -> JobId {
        let id = self.next_job();
        self.insert_maintenance(
            id,
            Reclaim {
                key,
                bytes: 0,
                kind: ReclaimKind::Unlink {
                    truncate: None,
                    failed_truncate_bytes: 0,
                },
            },
        );
        id
    }

    #[cfg(test)]
    pub(crate) fn remove_maintenance_for_test(&mut self, id: &JobId) {
        let _ = self.remove_maintenance(id);
    }

    #[cfg(test)]
    pub(crate) fn finish_pending_reclaim_for_test(&mut self, id: JobId) {
        let mut events = Vec::new();
        self.apply(
            TransportEvent::Unlinked {
                id,
                result: Ok(()),
            },
            &mut events,
        );
    }

    pub(crate) fn has_held_spills(&self) -> bool {
        !self.held.is_empty()
    }

    /// Uncharged, unready descendants of the oldest unpinned durable disk record
    /// outside `protected`'s chain whose entire descendant subtree consists of
    /// removable uncharged shadows matching `eligible`, ordered leaves-first.
    pub(crate) fn reclaimable_uncharged_subtree(
        &self,
        protected: Option<PrefixKey>,
        eligible: impl Fn(&PrefixKey) -> bool,
    ) -> Vec<PrefixKey> {
        let mut protected_chain = HashSet::new();
        let mut cursor = protected;
        while let Some(key) = cursor {
            if !protected_chain.insert(key) {
                break;
            }
            cursor = self.index.node(&key).and_then(|n| n.parent);
        }
        let mut subtree = Vec::new();
        for root in self.index.ordered() {
            if !root.ready
                || root.location.bytes == 0
                || root.location.failed
                || root.pinned()
                || root.children() == 0
                || protected_chain.contains(&root.key)
                || !self.drain_node_reclaimable(root)
            {
                continue;
            }
            subtree.clear();
            let mut head = 0usize;
            let mut valid = true;
            for &child in root.child_keys() {
                subtree.push(child);
            }
            while head < subtree.len() {
                let key = subtree[head];
                head += 1;
                let Some(desc) = self.index.node(&key) else {
                    valid = false;
                    break;
                };
                if desc.ready
                    || desc.location.bytes != 0
                    || desc.location.failed
                    || desc.pins() > 1
                    || protected_chain.contains(&key)
                    || !eligible(&key)
                {
                    valid = false;
                    break;
                }
                for &child in desc.child_keys() {
                    subtree.push(child);
                }
            }
            if valid && !subtree.is_empty() {
                subtree.reverse();
                return subtree;
            }
        }
        Vec::new()
    }

    pub fn next_job(&mut self) -> super::JobId {
        let id = super::JobId(self.next_job);
        self.next_job += 1;
        id
    }

    pub fn record(&self, key: &PrefixKey) -> Option<&DiskRecord> {
        self.index.node(key).map(|node| &node.location)
    }

    /// Keys whose files were unlinked since the previous call.
    pub fn take_evicted(&mut self) -> Vec<PrefixKey> {
        std::mem::take(&mut self.evicted)
    }

    /// Drain the transport's completions without applying them, for a
    /// composite store that drives the transport directly.
    pub fn poll_transport(&mut self, events: &mut Vec<TransportEvent>) -> Result<()> {
        self.reclaim_inputs();
        self.transport.poll(events)
    }

    fn accepts_children(&self, key: &PrefixKey) -> bool {
        self.index
            .node(key)
            .is_some_and(|node| !node.location.failed)
    }

    /// The one parent choice for a published checkpoint, used by the planner and
    /// by the row decision so a record's row and its link agree: the first
    /// offered ancestor this index accepts children under (skipping any `excluded` keys).
    fn select_parent_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> Option<PrefixKey> {
        checkpoint
            .offered()
            .filter(|key| {
                !excluded.is_some_and(|set| set.contains(key)) && self.accepts_children(key)
            })
            .find(|key| {
                checkpoint
                    .tail_below(key, self.layout.page_tokens)
                    .is_some()
            })
    }

    /// Borrowed record shape for a published checkpoint: a child of its
    /// selected ancestor when the parent is indexed, otherwise a root record
    /// holding the whole chain.
    pub(crate) fn plan_record_slice_excluding<'a>(
        &self,
        checkpoint: &'a PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> (Option<PrefixKey>, &'a [PageId]) {
        if let Some(node) = self.index.node(&checkpoint.key) {
            let parent = node.parent;
            let first = parent.map_or(0, |p| p.consumed_tokens / self.layout.page_tokens) as usize;
            return (parent, &checkpoint.chain_pages[first..]);
        }
        let parent = self.select_parent_excluding(checkpoint, excluded);
        let tail = parent
            .and_then(|key| checkpoint.tail_below(&key, self.layout.page_tokens))
            .unwrap_or(&checkpoint.chain_pages);
        (parent, tail)
    }

    /// The record shape for a published checkpoint: a child of its selected
    /// ancestor when the parent is indexed, otherwise a root record holding the
    /// whole chain. The remnant of a failed write, which has neither a row nor
    /// readable pages, counts as absent.
    pub fn plan_record(
        &self,
        checkpoint: &PublishedCheckpoint,
    ) -> (Option<PrefixKey>, Vec<PageId>) {
        self.plan_record_excluding(checkpoint, None)
    }

    pub(crate) fn plan_record_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> (Option<PrefixKey>, Vec<PageId>) {
        let (parent, tail) = self.plan_record_slice_excluding(checkpoint, excluded);
        (parent, tail.to_vec())
    }

    /// Parent and tail page count for a published checkpoint without cloning
    /// its page list.
    pub(crate) fn plan_record_meta_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> (Option<PrefixKey>, usize) {
        let (parent, tail) = self.plan_record_slice_excluding(checkpoint, excluded);
        (parent, tail.len())
    }

    #[cfg(test)]
    pub(crate) fn covered_endpoint(
        &self,
        checkpoint: &PublishedCheckpoint,
        readable: impl Fn(&Node<DiskRecord>) -> bool,
    ) -> bool {
        self.covered_endpoint_excluding(checkpoint, None, readable)
    }

    pub(crate) fn covered_endpoint_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
        readable: impl Fn(&Node<DiskRecord>) -> bool,
    ) -> bool {
        let held = self.index.node(&checkpoint.key);
        let parent = held.map_or_else(
            || self.select_parent_excluding(checkpoint, excluded),
            |n| n.parent,
        );
        let role = held.map_or(checkpoint.capture_role, |n| {
            n.location
                .header
                .capture_role()
                .merge(checkpoint.capture_role)
        });
        self.index.covered_endpoint(
            checkpoint.key,
            parent,
            role,
            held.map_or(0, |n| n.children()),
            readable,
        )
    }

    pub(crate) fn needs_row_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> bool {
        self.index
            .node(&checkpoint.key)
            .is_some_and(|n| n.location.failed)
            || !self.covered_endpoint_excluding(checkpoint, excluded, |n| {
                n.ready || self.outbound.values().any(|write| write.key == n.key)
            })
    }

    fn needs_row(&self, checkpoint: &PublishedCheckpoint) -> bool {
        self.needs_row_excluding(checkpoint, None)
    }

    pub fn store_status(&self, checkpoint: &PublishedCheckpoint) -> Result<Option<StoreOutcome>> {
        self.store_status_with_row_excluding(checkpoint, self.needs_row(checkpoint), None)
    }

    pub(crate) fn store_status_with_row_excluding(
        &self,
        checkpoint: &PublishedCheckpoint,
        row: bool,
        excluded: Option<&HashSet<PrefixKey>>,
    ) -> Result<Option<StoreOutcome>> {
        if checkpoint.tail_pages > checkpoint.chain_pages.len() {
            return Err(invalid("published checkpoint tail exceeds its chain"));
        }
        if let Some(node) = self.index.node(&checkpoint.key) {
            let stored = node.location.header.capture_role();
            let covers = stored.merge(checkpoint.capture_role) == stored;
            if node.ready && covers && ((node.row && self.index.complete(&checkpoint.key)) || !row)
            {
                return Ok(Some(StoreOutcome::Present));
            }
            let writing = self.outbound.values().any(|write| write.key == checkpoint.key);
            if (!node.ready && !node.location.failed)
                || writing
                || (node.row && covers)
                || node.pinned()
            {
                return Ok(Some(StoreOutcome::Retry(StoreReason::Inflight)));
            }
        }
        if self.has_pending_reclaim(checkpoint.key) {
            return Ok(Some(StoreOutcome::Retry(StoreReason::Inflight)));
        }
        if self.outbound.len() >= RECORDS_IN_FLIGHT {
            return Ok(Some(StoreOutcome::Retry(StoreReason::Queue)));
        }
        let (parent, tail) = self.plan_record_excluding(checkpoint, excluded);
        let header = Header::new(
            &self.geometry,
            self.identity,
            self.fingerprint,
            checkpoint.key,
            parent,
            checkpoint.bucket,
            tail.len() as u32,
            SystemTime::now(),
        )?;
        let mut footprint = header.length(row);
        let mut cursor = parent;
        while let Some(key) = cursor {
            let node = &self.index[&key];
            // Admission pins the immediate parent. Older protected rows still count.
            let bytes = if Some(key) == parent && node.location.bytes != 0 {
                node.location.bytes
            } else {
                let protected = Some(key) == parent
                    || node.parent.is_none()
                    || node.location.header.capture_role() != crate::CaptureRole::Endpoint;
                node.location.header.length(node.row && protected)
            };
            footprint = footprint.saturating_add(bytes);
            cursor = node.parent;
        }
        Ok((footprint > self.limit).then_some(StoreOutcome::Oversize))
    }

    /// With `reserve=false`, index only uncharged metadata for a DRAM copy.
    /// Make room for `tail_pages` and, when requested, a row; index it as writing, pin it,
    /// and return its header and file names; `None` when evicting every
    /// unpinned record would still not bring it under the limit. The key must
    /// be absent or eligible for replacement. Its parent may still be writing.
    /// The parent is pinned while room is made, so eviction neither
    /// unlinks nor compacts it, and removing its other children never cascades
    /// into it, before the record names it.
    pub(crate) fn reserve_capture(
        &mut self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        reserve: bool,
        capture_role: crate::CaptureRole,
    ) -> Result<Option<(Header, PathBuf, PathBuf)>> {
        if self.has_pending_reclaim(key) {
            return Ok(None);
        }
        let parked = self
            .index
            .node(&key)
            .is_some_and(|n| n.location.bytes == 0 && !n.location.failed);
        let capture_role = self.index.node(&key).map_or(capture_role, |node| {
            node.location.header.capture_role().merge(capture_role)
        });
        let replacement = if let Some(node) = self.index.node(&key).filter(|_| !parked) {
            let stored = node.location.header.capture_role();
            if node.ready && node.row && stored == capture_role {
                return Err(invalid("host record key is already indexed"));
            }
            let writing = self.outbound.values().any(|write| write.key == key);
            if (!node.ready && !node.location.failed) || writing || node.pinned() {
                return Ok(None);
            }
            if node.parent != parent || node.tail_pages != tail_pages {
                return Err(invalid(
                    "replacement must preserve the stored parent and page tail",
                ));
            }
            Some(Replacement {
                location: node.location.clone(),
                row: node.row,
            })
        } else {
            None
        };
        if let Some(parent) = &parent
            && !self.accepts_children(parent)
        {
            return Err(invalid(
                "host record parent is not indexed or is the remnant of a failed write",
            ));
        }
        let tail = u32::try_from(tail_pages)
            .map_err(|_| invalid(format!("a record cannot hold {tail_pages} tail pages")))?;
        let header = Header::new(
            &self.geometry,
            self.identity,
            self.fingerprint,
            key,
            parent,
            bucket,
            tail,
            SystemTime::now(),
        )?
        .with_capture_role(capture_role);
        let bytes = header.length(row);
        if let Some(parent) = &parent {
            self.index.pin(parent)?;
        }
        if replacement.is_some() {
            self.index.pin(&key)?;
        }
        let room = if reserve {
            self.make_room(bytes)
        } else {
            Ok(true)
        };
        if replacement.is_some() {
            self.index.unpin(&key)?;
        }
        if let Some(parent) = &parent {
            self.index.unpin(parent)?;
        }
        if !room? {
            return Ok(None);
        }
        if reserve
            && let Some(budget) = &self.budget
            && !budget.reserve_checkpoint(bytes)
        {
            return Ok(None);
        }
        let bytes = if reserve { bytes } else { 0 };
        let path = self.directory().join(record::file_name(&key));
        let temporary = self.directory().join(record::temporary_name(&key));
        let location = DiskRecord {
            path: path.clone(),
            shard_packed: crate::shared::packed::ShardPacked::from_header(&header),
            header: header.clone(),
            bytes,
            failed: false,
        };
        if parked {
            let old_bytes = self.index.node(&key).unwrap().location.bytes;
            self.index.node_mut(&key).unwrap().location = location;
            if old_bytes == 0 && bytes > 0 {
                self.reserved_records += 1;
            }
            self.reserved_bytes += bytes;
        } else if let Some(old) = replacement {
            let was_ready = self.index.node(&key).unwrap().ready;
            if was_ready {
                self.committed_records -= 1;
                self.committed_bytes -= old.location.bytes;
            }
            self.replacements.insert(key, old);
            self.index.node_mut(&key).unwrap().location = location;
            self.index.set_ready(&key, false)?;
            if bytes > 0 {
                self.reserved_records += 1;
                self.reserved_bytes += bytes;
            }
        } else {
            self.index
                .insert(key, parent, bucket, tail_pages, row, false, location)?;
            if bytes > 0 {
                self.reserved_records += 1;
                self.reserved_bytes += bytes;
            }
        }
        if !parked {
            self.index.pin(&key)?;
        }
        self.used += bytes;
        self.largest = self.largest.max(bytes);
        self.stats.progress += 1;
        Ok(Some((header, temporary, path)))
    }

    /// Finish a reserved record: a successful write makes it ready; a failed
    /// one returns its bytes to the budget and drops it from the index.
    pub fn commit_record(
        &mut self,
        key: PrefixKey,
        result: Result<u64>,
        header: Option<Header>,
    ) -> Result<()> {
        self.finish_record(key, result, header, None, true)
    }

    pub(crate) fn commit_record_with_packed(
        &mut self,
        key: PrefixKey,
        result: Result<u64>,
        header: Option<Header>,
        shard_packed: Option<crate::shared::packed::ShardPacked>,
    ) -> Result<()> {
        self.finish_record(key, result, header, shard_packed, true)
    }

    fn finish_record(
        &mut self,
        key: PrefixKey,
        result: Result<u64>,
        header: Option<Header>,
        shard_packed: Option<crate::shared::packed::ShardPacked>,
        prior_readable: bool,
    ) -> Result<()> {
        self.stats.progress += 1;
        if let Ok(bytes) = &result {
            let node = self
                .index
                .node_mut(&key)
                .ok_or_else(|| invalid("cannot commit an unindexed host record"))?;
            if let Some(header) = header {
                node.location.header = header;
            }
            node.location.shard_packed =
                crate::shared::packed::ShardPacked::from_header(&node.location.header);
            if let Some(summary) = shard_packed {
                node.location.shard_packed.merge(&summary);
            }
            if node.location.header.replicated() {
                self.stats.packed_records[1] += 1;
            } else {
                self.stats.per_rank_records[1] += 1;
            }
            let prev_bytes = node.location.bytes;
            self.used -= prev_bytes;
            self.used += *bytes;
            if prev_bytes > 0 {
                self.reserved_bytes -= prev_bytes;
            } else if *bytes > 0 {
                self.reserved_records += 1;
            }
            self.reserved_bytes += *bytes;
            node.location.bytes = *bytes;
            node.row = node.location.header.row_present(*bytes);
            if let Some(parent) = node.parent {
                self.thinning.insert(parent);
            }
        }
        if let Some(old) = self.replacements.remove(&key) {
            let node = self.index.node_mut(&key).unwrap();
            let reserved_bytes = node.location.bytes;
            self.reserved_records -= 1;
            self.reserved_bytes -= reserved_bytes;
            let ready = if result.is_ok() {
                self.thinning.remove(&key);
                self.used -= old.location.bytes;
                self.committed_records += 1;
                self.committed_bytes += reserved_bytes;
                self.stats.row_refills += 1;
                self.stats.stored += 1;
                self.stats.bytes_out += result.as_ref().copied().unwrap();
                self.evicted.push(key);
                true
            } else {
                self.stats.store_failed += 1;
                if prior_readable && !old.location.failed {
                    self.used -= node.location.bytes;
                    self.committed_records += 1;
                    self.committed_bytes += old.location.bytes;
                    node.row = old.row;
                    node.location = old.location;
                    true
                } else if prior_readable {
                    // Replacement failed before overwriting the corrupt file; restore the
                    // failed record's accounting without making it readable again.
                    self.used -= node.location.bytes;
                    node.location = old.location;
                    node.row = false;
                    false
                } else {
                    // A failed cleanup can leave a complete replacement on one rank.
                    self.used -= old.location.bytes;
                    node.location.failed = true;
                    node.row = false;
                    false
                }
            };
            self.index.set_ready(&key, ready)?;
            self.index.unpin(&key)?;
            if !prior_readable {
                self.evicted.push(key);
                if self.index.node(&key).unwrap().children() == 0 {
                    let removed = self.index.remove(&key, |_| false)?;
                    self.unlink_batch(removed)?;
                }
            }
            self.sync_budget();
            return Ok(());
        }
        match result {
            Ok(bytes) => {
                self.index.set_ready(&key, true)?;
                self.index.unpin(&key)?;
                if bytes > 0 {
                    self.reserved_records -= 1;
                    self.reserved_bytes -= bytes;
                }
                self.committed_records += 1;
                self.committed_bytes += bytes;
                self.stats.stored += 1;
                self.stats.bytes_out += bytes;
            }
            Err(_) => {
                self.stats.store_failed += 1;
                self.discard(&key)?;
            }
        }
        self.sync_budget();
        Ok(())
    }

    pub(crate) fn preserves_all_committed(&self) -> bool {
        self.preserve_committed
            && self
                .drain_eviction
                .as_ref()
                .is_none_or(|drain| drain.cutoff_accessed == 0)
    }

    fn drain_node_reclaimable(&self, node: &Node<DiskRecord>) -> bool {
        let Some(drain) = &self.drain_eviction else {
            return !self.preserve_committed;
        };
        node.accessed() < drain.cutoff_accessed && !drain.protected.contains(&node.key)
    }

    /// Report whether free retention bytes plus committed records strictly colder than
    /// the active drain cutoff (and not written during this drain) can cover `bytes`
    /// without mutating warmer or drain-protected records.
    fn drain_can_reclaim(&self, bytes: u64) -> bool {
        let Some(drain) = &self.drain_eviction else {
            return false;
        };
        if drain.cutoff_accessed == 0 {
            return false;
        }
        let effective_limit = self
            .budget
            .as_ref()
            .map_or(self.limit, |budget| budget.checkpoint_limit())
            .min(self.limit);
        if bytes > effective_limit {
            return false;
        }
        let needed = self
            .used
            .saturating_add(bytes)
            .saturating_sub(effective_limit);
        if needed == 0 {
            return true;
        }
        let mut eligible: Vec<&Node<DiskRecord>> = self
            .index
            .ordered()
            .take_while(|node| node.accessed() < drain.cutoff_accessed)
            .filter(|node| node.ready && !node.pinned() && !drain.protected.contains(&node.key))
            .collect();
        if eligible.is_empty() {
            return false;
        }
        // Visit deeper descendants before their parents so subtree evictability
        // propagates bottom-up in one pass.
        eligible.sort_unstable_by(|a, b| b.key.consumed_tokens.cmp(&a.key.consumed_tokens));
        let mut whole_evictable: HashSet<PrefixKey> = HashSet::with_capacity(eligible.len());
        let mut reclaimed = 0u64;
        for node in &eligible {
            if node
                .child_keys()
                .iter()
                .all(|child| whole_evictable.contains(child))
            {
                whole_evictable.insert(node.key);
                reclaimed = reclaimed.saturating_add(node.location.bytes);
                if reclaimed >= needed {
                    return true;
                }
            }
        }
        // Surviving cold ancestors with a redundant row can still be row-thinned if
        // a surviving ready descendant retains a row below them.
        for node in &eligible {
            if whole_evictable.contains(&node.key) {
                continue;
            }
            let can_thin = node.row
                && node.location.header.capture_role() == crate::CaptureRole::Endpoint
                && node.parent.is_some()
                && self.index.has_row_below(&node.key, |desc| {
                    desc.ready && desc.row && !whole_evictable.contains(&desc.key)
                });
            if can_thin {
                let freed = node
                    .location
                    .bytes
                    .saturating_sub(node.location.header.row_segment);
                reclaimed = reclaimed.saturating_add(freed);
                if reclaimed >= needed {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn thin_rows(&mut self) {
        if !self.preserve_committed {
            self.thin_rows_for(self.layout.row_record_bytes.saturating_mul(2));
        }
    }

    fn free_retention_bytes(&self) -> u64 {
        self.budget
            .as_ref()
            .map_or(self.limit, |budget| budget.checkpoint_limit())
            .min(self.limit)
            .saturating_sub(self.used)
    }

    fn thin_rows_for(&mut self, headroom: u64) {
        if self.free_retention_bytes() > headroom {
            return;
        }
        let mut queued = self.index.thinning_order(&mut self.thinning);
        while self.maintenance.len() < MAINTENANCE_IN_FLIGHT {
            let Some(key) = queued.next() else {
                break;
            };
            if self.index[&key].location.header.capture_role() != crate::CaptureRole::Endpoint
                || !self.index.row_redundant(&key, true)
                || !self.index[&key].row
            {
                continue;
            }
            let node = &self.index[&key];
            if !self.index.has_row_below(&key, |n| n.ready && n.row) {
                self.thinning.insert(key);
                continue;
            }
            if !node.ready || node.pinned() || !self.drain_node_reclaimable(node) {
                self.thinning.insert(key);
            } else if self.compact(&key).is_ok() {
                self.index.drop_row(&key);
                self.stats.rows_thinned[1] += 1;
            }
            if self.free_retention_bytes() > headroom {
                break;
            }
        }
        self.thinning.extend(queued);
    }

    /// Evict until `bytes` more fit under the limit; false when nothing
    /// evictable remains, and false before evicting anything when `bytes`
    /// alone exceed the limit.
    fn make_room(&mut self, bytes: u64) -> Result<bool> {
        self.make_room_inner(bytes, true)
    }

    fn make_room_inner(&mut self, bytes: u64, request_input_reclaim: bool) -> Result<bool> {
        if bytes > self.limit {
            return Ok(false);
        }
        if self.free_retention_bytes() < bytes {
            if self.preserve_committed && !self.drain_can_reclaim(bytes) {
                return Ok(false);
            }
            self.thin_rows_for(bytes);
        }
        while self.free_retention_bytes() < bytes {
            if self.preserves_all_committed() {
                return Ok(false);
            }
            if self.drain_eviction.is_none() && self.spill && self.retire_for(bytes) {
                return Ok(false);
            }
            // At the truncate cap, whole-record eviction can precede further row reclaim.
            let spill = self.spill;
            let announce = self.announce.as_ref();
            let layout = &self.layout;
            let policy = self.pool_spill_policy;
            let drain = self.drain_eviction.as_ref();
            match self.index.evict(
                true,
                |node| {
                    drain.is_none_or(|d| {
                        node.accessed() < d.cutoff_accessed && !d.protected.contains(&node.key)
                    }) && (node.children() == 0
                        || (node.parent.is_some()
                            && node.location.header.capture_role()
                                == crate::CaptureRole::Endpoint))
                },
                |node| {
                    drain.is_some_and(|d| {
                        node.accessed() >= d.cutoff_accessed || d.protected.contains(&node.key)
                    }) || (spill
                        && announce.is_some_and(|a| a.view.contains(&node.key))
                        && policy.is_none_or(|p| {
                            p.standalone_profitable(
                                disk_pool_chain_bytes_for_node(layout, node),
                                node.prefill_saved_ns,
                            )
                        }))
                },
            ) {
                Some(Eviction::Leaves(nodes)) => {
                    if self.spill
                        && let Some(announce) = self.announce.as_ref()
                    {
                        for node in &nodes {
                            if announce.view.contains(&node.key)
                                && self.pool_spill_policy.is_some_and(|p| {
                                    !p.standalone_profitable(
                                        disk_pool_chain_bytes_for_node(&self.layout, node),
                                        node.prefill_saved_ns,
                                    )
                                })
                            {
                                self.stats.spill_skipped_unprofitable[1] += 1;
                                self.stats.spill_skipped_unprofitable_bytes[1] +=
                                    self.layout
                                        .record_bytes_for(node.tail_pages as u64, node.row);
                            }
                        }
                    }
                    self.stats.dropped[3] += nodes.len() as u64;
                    self.unlink_batch(nodes)?;
                }
                Some(Eviction::Compacted(key)) => {
                    self.stats.dropped[3] += 1;
                    self.compact(&key)?;
                }
                None => {
                    if request_input_reclaim
                        && let Some(budget) = &self.budget
                    {
                        budget.request_input_reclaim(bytes);
                    }
                    return Ok(false);
                }
            }
        }
        Ok(self.budget.is_none()
            || self
                .used
                .saturating_add(self.pending_bytes())
                .saturating_add(bytes)
                <= self
                    .budget
                    .as_ref()
                    .unwrap()
                    .checkpoint_limit()
                    .min(self.limit))
    }

    pub(crate) fn pending_bytes(&self) -> u64 {
        self.maintenance
            .values()
            .map(|reclaim| match reclaim.kind {
                ReclaimKind::Unlink {
                    failed_truncate_bytes,
                    ..
                } => reclaim.bytes.saturating_add(failed_truncate_bytes),
                ReclaimKind::Truncate { .. } => reclaim.bytes,
            })
            .sum()
    }

    pub(crate) fn maintain(&mut self) {
        let progress = self.stats().progress;
        if !self.preserve_committed && self.spill && self.maintenance_progress != progress {
            self.maintenance_progress = progress;
            let target = crate::store::headroom(self.limit, self.largest)
                .saturating_add(self.pending_bytes());
            // Leaves already held for handover free their bytes on their own.
            let held: u64 = self.held.values().sum();
            self.thin_rows_for(target.saturating_sub(held));
            self.retire_for(target);
        }
    }

    /// Hold bounded cold leaves for handover until they cover the demand.
    /// A full tier waits while any such records remain held.
    fn retire_for(&mut self, bytes: u64) -> bool {
        let limit = self
            .budget
            .as_ref()
            .map_or(self.limit, |b| b.checkpoint_limit())
            .min(self.limit);
        let mut freed: u64 = self.held.values().sum();
        for _ in 0..crate::pool::cascade::MOVES_MAX {
            if self.used.saturating_sub(freed).saturating_add(bytes) <= limit
                || self.held.len() >= crate::pool::cascade::MOVES_MAX
            {
                break;
            }
            let announce = self.announce.as_ref();
            let Some(key) = self.index.candidate(false, |node| {
                announce.is_some_and(|a| a.view.contains(&node.key))
                    && self.spill_eligible_pool_node(node)
            }) else {
                break;
            };
            let Some(node) = self.index.node(&key) else {
                break;
            };
            let retiring = Retiring {
                descendant_row: false,
                tier: PoolTier::Nvme,
                capture_role: node.location.header.capture_role(),
                child_paths: node.children(),
                key,
                parent: node.parent,
                ancestor_keys: self.index.ancestor_keys(&key),
                bucket: node.bucket,
                tail_pages: node.tail_pages,
                row: node.row
                    && !self.index.covered_endpoint(
                        key,
                        node.parent,
                        node.location.header.capture_role(),
                        node.children(),
                        |n| n.ready,
                    ),
            };
            let node_bytes = node.location.bytes;
            if self.index.pin(&key).is_err() {
                break;
            }
            freed += node_bytes;
            self.held.insert(key, node_bytes);
            self.retiring.push(retiring);
        }
        !self.held.is_empty()
    }

    /// The move of a held record ended: unlink it, or let it be offered again.
    fn retired(&mut self, key: &PrefixKey, how: Retirement) -> Result<()> {
        if self.held.remove(key).is_none() {
            return Ok(());
        }
        self.index.unpin(key)?;
        self.stats.held[1] += u64::from(how == Retirement::Failed);
        self.stats.progress += 1;
        if how != Retirement::Failed {
            self.finishing.push(*key);
            self.finish_retired()?;
        }
        Ok(())
    }

    /// Unlink the records whose moves ended, once no export pin still reads
    /// them. A record that gained a child meanwhile stays.
    fn finish_retired(&mut self) -> Result<()> {
        let mut finishing = std::mem::take(&mut self.finishing);
        let mut result = Ok(());
        finishing.retain(|key| {
            if self.index.node(key).is_some_and(|node| node.pinned()) {
                return true;
            }
            if let Ok(removed) = self.index.remove(key, |_| false) {
                for node in removed {
                    if let Err(error) = self.unlink(node) {
                        result = Err(error);
                    }
                }
                self.stats.progress += 1;
            }
            false
        });
        self.finishing = finishing;
        result
    }

    fn remove_node_accounting(&mut self, ready: bool, failed: bool, bytes: u64) {
        if ready {
            self.committed_records -= 1;
            self.committed_bytes = self.committed_bytes.saturating_sub(bytes);
        } else if !failed && bytes > 0 {
            self.reserved_records -= 1;
            self.reserved_bytes = self.reserved_bytes.saturating_sub(bytes);
        }
    }

    fn adjust_node_bytes(&mut self, ready: bool, failed: bool, bytes: u64, add: bool) {
        let target = if ready {
            &mut self.committed_bytes
        } else if !failed {
            &mut self.reserved_bytes
        } else {
            return;
        };
        *target = if add {
            target.saturating_add(bytes)
        } else {
            target.saturating_sub(bytes)
        };
    }

    /// Return a removed node's bytes to the budget and unlink its file.
    fn unlink(&mut self, node: Node<DiskRecord>) -> Result<()> {
        self.thinning.remove(&node.key);
        self.remove_node_accounting(node.ready, node.location.failed, node.location.bytes);
        self.used = self.used.saturating_sub(node.location.bytes);
        if node.location.bytes == 0 {
            return Ok(());
        }
        let id = self.next_job();
        let mut paired_truncate = None;
        for (&pending_id, pending) in &mut self.maintenance {
            if pending.key == node.key
                && let ReclaimKind::Truncate { unlink } = &mut pending.kind
                && *unlink == PairedUnlink::None
            {
                *unlink = PairedUnlink::Pending(id);
                paired_truncate = Some(pending_id);
                break;
            }
        }
        self.insert_maintenance(
            id,
            Reclaim {
                key: node.key,
                kind: ReclaimKind::Unlink {
                    truncate: paired_truncate,
                    failed_truncate_bytes: 0,
                },
                bytes: node.location.bytes,
            },
        );
        self.sync_budget();
        if let Err(error) = self.transport.unlink(id, node.location.path) {
            self.apply(
                TransportEvent::Unlinked {
                    id,
                    result: Err(error.clone()),
                },
                &mut Vec::new(),
            );
            return Err(error);
        }
        self.evicted.push(node.key);
        Ok(())
    }

    /// Unlink every removed node in a batch, preserving the first submission error
    /// so counters stay synchronized with `self.index` even when an earlier unlink fails.
    fn unlink_batch(&mut self, nodes: Vec<Node<DiskRecord>>) -> Result<()> {
        let mut first_error = None;
        for node in nodes {
            if let Err(error) = self.unlink(node) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    pub(crate) fn outbound_keys(&self) -> impl Iterator<Item = PrefixKey> + '_ {
        self.outbound.values().map(|write| write.key)
    }

    pub(crate) fn expire(&mut self, key: PrefixKey) -> Result<()> {
        let removed = self.index.remove(&key, |_| false)?;
        for node in &removed {
            if node.location.bytes == 0 {
                self.evicted.push(node.key);
            }
            // Unready records are parked memory copies in a composite.
            self.stats.expired[usize::from(node.ready)] += 1;
        }
        self.unlink_batch(removed)
    }

    /// Remove an uncharged, unready metadata node (such as an evicted DRAM-only entry)
    /// without issuing any disk I/O or cascading into its parent. Returns `Ok(true)` if
    /// removed or absent, `Ok(false)` if still referenced by another pin or child.
    pub(crate) fn remove_uncharged(&mut self, key: &PrefixKey) -> Result<bool> {
        let Some(node) = self.index.node(key) else {
            return Ok(true);
        };
        if node.ready || node.location.bytes != 0 || node.location.failed {
            return Ok(false);
        }
        if node.children() != 0 || node.pins() > 1 {
            return Ok(false);
        }
        if node.pins() == 1 {
            self.index.unpin(key)?;
        }
        let node = self.index.remove_node(key)?;
        self.thinning.remove(&node.key);
        self.remove_node_accounting(node.ready, node.location.failed, node.location.bytes);
        debug_assert_eq!(node.location.bytes, 0);
        Ok(true)
    }

    /// Remove a bottom-up batch of uncharged, unready metadata nodes with single-pass
    /// bucket and child-list cleanup (avoiding per-node scans) without issuing disk I/O
    /// or cascading into surviving parents.
    pub(crate) fn remove_uncharged_batch(&mut self, keys: &[PrefixKey]) -> Result<Vec<PrefixKey>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut removable = Vec::with_capacity(keys.len());
        let mut removable_set = HashSet::with_capacity(keys.len());
        for &key in keys {
            if removable_set.contains(&key) {
                continue;
            }
            let Some(node) = self.index.node(&key) else {
                continue;
            };
            if node.ready
                || node.location.bytes != 0
                || node.location.failed
                || node.pins() > 1
                || !node.child_keys().iter().all(|c| removable_set.contains(c))
            {
                continue;
            }
            removable_set.insert(key);
            removable.push(key);
        }
        if removable.is_empty() {
            return Ok(Vec::new());
        }
        for &key in &removable {
            if self.index.node(&key).is_some_and(|node| node.pins() == 1) {
                self.index.unpin(&key)?;
            }
        }
        let nodes = self.index.remove_nodes(&removable)?;
        let mut removed = Vec::with_capacity(nodes.len());
        for node in nodes {
            self.thinning.remove(&node.key);
            self.remove_node_accounting(node.ready, node.location.failed, node.location.bytes);
            debug_assert_eq!(node.location.bytes, 0);
            removed.push(node.key);
        }
        Ok(removed)
    }

    /// Expire an uncharged, unready metadata shadow without cascading into its parent.
    pub(crate) fn expire_uncharged(&mut self, key: &PrefixKey) -> Result<bool> {
        let removed = self.remove_uncharged(key)?;
        if removed {
            self.stats.expired[0] += 1;
        }
        Ok(removed)
    }

    /// Uncompressed logical chain bytes restored from the pool when starting at zero
    /// resident tokens, matching pool admission's byte-rate denominator.
    #[cfg(test)]
    fn pool_chain_bytes_for_node(&self, node: &Node<DiskRecord>) -> u64 {
        disk_pool_chain_bytes_for_node(&self.layout, node)
    }

    fn spill_eligible_pool_node(&self, node: &Node<DiskRecord>) -> bool {
        disk_pool_eligible_node(&self.layout, self.pool_spill_policy, &self.index, node)
    }

    /// Whether a standalone restore of `checkpoint` from local NVMe beats the
    /// write-side profitability threshold. When `composite_rates` is `Some((disk_rate, memory_rate))`,
    /// charges both disk read and DRAM-to-GPU upload to match composite cold admission.
    fn spill_eligible_nvme_with_rates(
        &self,
        checkpoint: &PublishedCheckpoint,
        row: bool,
        composite_rates: Option<(f64, f64)>,
    ) -> (bool, u64) {
        let pages = checkpoint.key.consumed_tokens / self.layout.page_tokens;
        let raw_bytes = self.layout.record_bytes_for(pages, row);
        let transfer_seconds = match composite_rates {
            Some((disk_rate, memory_rate)) => {
                raw_bytes as f64 / disk_rate.max(1.0) + raw_bytes as f64 / memory_rate.max(1.0)
            }
            None => raw_bytes as f64 / self.active_inbound_rate.get().max(1.0),
        };
        (
            crate::store::standalone_spill_profitable(transfer_seconds, checkpoint.prefill_saved_ns),
            raw_bytes,
        )
    }

    #[cfg(test)]
    fn spill_eligible_nvme(&self, checkpoint: &PublishedCheckpoint, row: bool) -> (bool, u64) {
        self.spill_eligible_nvme_with_rates(checkpoint, row, None)
    }

    pub(crate) fn store_excluding(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        excluded: Option<&HashSet<PrefixKey>>,
        composite_rates: Option<(f64, f64)>,
    ) -> Result<StoreOutcome> {
        let row = self.needs_row_excluding(checkpoint, excluded);
        if let Some(outcome) = self.store_status_with_row_excluding(checkpoint, row, excluded)? {
            self.stats.store_skipped += 1;
            if outcome == StoreOutcome::Present {
                if checkpoint.prefill_saved_ns > 0
                    && self.index.prefill_saved_ns(&checkpoint.key) == 0
                {
                    self.index
                        .set_prefill_saved_ns(&checkpoint.key, checkpoint.prefill_saved_ns);
                }
                self.index.touch_ancestors(&checkpoint.key);
            }
            self.stats.dropped[4] += u64::from(outcome == StoreOutcome::Oversize);
            return Ok(outcome);
        }
        let (parent, tail) = self.plan_record_excluding(checkpoint, excluded);
        let (eligible, _) = self.spill_eligible_nvme_with_rates(checkpoint, row, composite_rates);
        if !eligible {
            self.stats.spill_skipped_unprofitable[0] += 1;
            self.stats.spill_skipped_unprofitable_bytes[0] +=
                self.layout.record_bytes_for(tail.len() as u64, row);
            self.stats.store_skipped += 1;
            return Ok(StoreOutcome::Unprofitable);
        }
        if self.retry_after.is_some() {
            self.stats.store_skipped += 1;
            return Ok(StoreOutcome::Retry(StoreReason::Budget));
        }
        let Some((header, temporary, path)) = self.reserve_capture(
            checkpoint.key,
            parent,
            checkpoint.bucket,
            tail.len(),
            row,
            true,
            checkpoint.capture_role,
        )?
        else {
            self.stats.store_skipped += 1;
            return Ok(StoreOutcome::Retry(StoreReason::Budget));
        };
        let id = self.next_job();
        let detect = self.announce.is_none() && self.geometry.len() > 1;
        self.index
            .set_published_ancestors(&checkpoint.key, parent, &checkpoint.ancestors);
        self.index
            .set_prefill_saved_ns(&checkpoint.key, checkpoint.prefill_saved_ns);
        let write = if row {
            self.transport
                .store(id, header, temporary, path, checkpoint, detect)
        } else {
            self.transport.store_empty(id, header, temporary, path)
        };
        if let Err(error) = write {
            self.commit_record(checkpoint.key, Err(error.clone()), None)?;
            return Err(error);
        }
        self.outbound.insert(
            id,
            Outbound {
                checkpoint: checkpoint.id,
                key: checkpoint.key,
                started: Instant::now(),
            },
        );
        Ok(StoreOutcome::Queued)
    }

    /// Drop a compacted node's row segment from its file and the budget.
    fn compact(&mut self, key: &PrefixKey) -> Result<()> {
        let node = self
            .index
            .node_mut(key)
            .ok_or_else(|| invalid("cannot compact an unindexed host record"))?;
        let ready = node.ready;
        let failed = node.location.failed;
        let length = node.location.header.row_segment;
        let freed = node.location.bytes.saturating_sub(length);
        node.location.bytes = length;
        let path = node.location.path.clone();
        self.used = self.used.saturating_sub(freed);
        self.adjust_node_bytes(ready, failed, freed, false);
        let id = self.next_job();
        self.insert_maintenance(
            id,
            Reclaim {
                key: *key,
                kind: ReclaimKind::Truncate {
                    unlink: PairedUnlink::None,
                },
                bytes: freed,
            },
        );
        self.sync_budget();
        if let Err(error) = self.transport.truncate(id, path, length) {
            self.apply(
                TransportEvent::Truncated {
                    id,
                    result: Err(error.clone()),
                },
                &mut Vec::new(),
            );
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn is_failed(&self, key: &PrefixKey) -> bool {
        self.index.node(key).is_some_and(|n| n.location.failed)
    }

    /// Quarantine a corrupt disk record whose pages failed checksum verification.
    /// Drops readiness and lookup eligibility so descendants cannot re-select it,
    /// while marking it `failed` so a subsequent capture can replace it in place
    /// once outstanding pins drain (instead of spinning in `Retry(Inflight)`).
    pub(crate) fn quarantine_corrupt(&mut self, key: &PrefixKey) {
        if let Some(node) = self.index.node(key) {
            let (ready, failed, bytes) = (node.ready, node.location.failed, node.location.bytes);
            self.remove_node_accounting(ready, failed, bytes);
        }
        let _ = self.index.set_ready(key, false);
        self.index.drop_row(key);
        if let Some(node) = self.index.node_mut(key) {
            node.location.failed = true;
        }
    }

    /// Drop a record whose write failed. It leaves the index unless children
    /// already name it as their parent; then it stays as a remnant without a
    /// row or a file until the last child is removed.
    fn discard(&mut self, key: &PrefixKey) -> Result<()> {
        self.index.unpin(key)?;
        self.thinning.remove(key);
        let node = self
            .index
            .node_mut(key)
            .ok_or_else(|| invalid("cannot discard an unindexed host record"))?;
        let ready = node.ready;
        let failed = node.location.failed;
        node.location.failed = true;
        let bytes = std::mem::take(&mut node.location.bytes);
        let children = node.children();
        self.remove_node_accounting(ready, failed, bytes);
        let _ = self.index.set_ready(key, false);
        self.used = self.used.saturating_sub(bytes);
        if children == 0 {
            let removed = self.index.remove(key, |_| false)?;
            self.unlink_batch(removed)?;
        } else {
            self.index.drop_row(key);
        }
        self.sync_budget();
        Ok(())
    }

    /// Plan the segments that restore a looked-up chain: the first record
    /// contributes its tail after the pages the GPU holds, every other record
    /// its whole tail, and the last record the row.
    pub fn plan_fetch(&self, chain: &Match) -> Result<Vec<FetchSegment>> {
        let last = chain
            .nodes
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("host record chain is empty"))?;
        let mut plan = Vec::with_capacity(chain.nodes.len());
        for (position, key) in chain.nodes.iter().enumerate() {
            let node = self
                .index
                .node(key)
                .ok_or_else(|| invalid("host record chain names an unindexed record"))?;
            if !node.ready {
                return Err(invalid(
                    "host record chain names a record whose write has not completed",
                ));
            }
            let skip = if position == 0 { chain.skip_pages } else { 0 };
            let pages = node.tail_pages.checked_sub(skip).ok_or_else(|| {
                invalid("host record chain skips more pages than its first record holds")
            })?;
            let row = position == last;
            if row && !node.row {
                return Err(invalid("host record chain ends at a record without a row"));
            }
            plan.push(FetchSegment {
                path: node.location.path.clone(),
                header: node.location.header.clone(),
                first_page: skip as u32,
                pages: pages as u32,
                row,
            });
        }
        Ok(plan)
    }

    /// A hit for `chain` priced at this store's measured active inbound rate.
    pub fn hit(&self, chain: Match) -> HostHit {
        let bytes = self.layout.record_bytes(chain.pages as u64);
        HostHit {
            key: chain.key,
            consumed_tokens: chain.consumed_tokens,
            resident_tokens: chain.resident_tokens,
            pages: chain.pages,
            bytes,
            tier: Tier::Nvme,
            pooled: false,
            estimated_seconds: bytes as f64 / self.active_inbound_rate.get().max(1.0),
            chain,
        }
    }

    /// Apply one transport completion to the index, counters, and rates.
    pub fn apply(&mut self, event: TransportEvent, events: &mut Vec<StoreEvent>) {
        self.stats.progress += 1;
        match event {
            TransportEvent::Stored { id, result, header } => {
                let shard_packed = self.transport.take_shard_packed(id);
                if self.outbound.contains_key(&id)
                    && result.as_ref().err().is_some_and(|e| {
                        e.carried().is_some_and(|e| e.is::<disk::ReplicaMismatch>())
                    })
                {
                    self.stats.abandoned_stores += 1;
                }
                self.finish_outbound(id, result, header.map(|h| *h), shard_packed, true, events);
            }
            TransportEvent::StoreInvalidated { id, error } => {
                let _ = self.transport.take_shard_packed(id);
                self.finish_outbound(id, Err(error), None, None, false, events);
            }
            TransportEvent::Fetched {
                id,
                result,
                excluded_wait,
            } => {
                let Some(job) = self.inbound.remove(&id) else {
                    return;
                };
                for key in &job.nodes {
                    let _ = self.index.unpin(key);
                }
                match &result {
                    Ok(bytes) => {
                        for key in job.nodes.iter().rev().skip(1).rev() {
                            self.index.access(key);
                        }
                        if let Some(key) = job.nodes.last() {
                            self.reused(*key);
                        }
                        self.stats.fetched += 1;
                        self.stats.restores_by_tier[crate::Tier::Nvme as usize] += 1;
                        self.stats.bytes_in += bytes;
                        self.stats.reused_tokens += job.tokens;
                        if *bytes > 0 && job.has_pages {
                            let elapsed = job.started.elapsed();
                            observe_inbound_rate(
                                &mut self.inbound_rate,
                                job.logical_bytes,
                                elapsed,
                                job.rode_preexisting,
                            );
                            observe_inbound_rate(
                                &mut self.active_inbound_rate,
                                job.logical_bytes,
                                elapsed.saturating_sub(excluded_wait),
                                job.rode_preexisting,
                            );
                        }
                    }
                    Err(error) => {
                        self.stats.fetch_failed += 1;
                        // Only failures opening or reading the record file
                        // invalidate the lookup row; other failures keep it.
                        if error.is_record_read()
                            && let Some(endpoint) = job.nodes.last()
                        {
                            // Its pages stay in the index for descendants that
                            // hold it as an ancestor; only its lookup row is dropped.
                            self.index.drop_row(endpoint);
                        }
                    }
                }
                events.push(StoreEvent::Fetched {
                    key: job.key,
                    result,
                });
            }
            TransportEvent::Truncated { id, result } | TransportEvent::Unlinked { id, result } => {
                let Some(reclaim) = self.remove_maintenance(&id) else {
                    return;
                };
                match reclaim.kind {
                    ReclaimKind::Truncate { unlink } => match unlink {
                        PairedUnlink::None | PairedUnlink::Failed => {
                            if result.is_err() {
                                // The file keeps its row bytes until the next startup scan
                                // reconciles the directory. For `PairedUnlink::Failed`, the
                                // record is already out of the index, so only `self.used` updates.
                                if let Some(node) = self.index.node_mut(&reclaim.key)
                                    && node.location.bytes == node.location.header.row_segment
                                {
                                    let (ready, failed) = (node.ready, node.location.failed);
                                    node.location.bytes += reclaim.bytes;
                                    self.adjust_node_bytes(ready, failed, reclaim.bytes, true);
                                }
                                self.used = self.used.saturating_add(reclaim.bytes);
                            }
                        }
                        PairedUnlink::Pending(unlink_id) => {
                            if let Some(Reclaim {
                                kind:
                                    ReclaimKind::Unlink {
                                        truncate,
                                        failed_truncate_bytes,
                                    },
                                ..
                            }) = self.maintenance.get_mut(&unlink_id)
                            {
                                *truncate = None;
                                if result.is_err() {
                                    *failed_truncate_bytes =
                                        failed_truncate_bytes.saturating_add(reclaim.bytes);
                                }
                            }
                        }
                        PairedUnlink::Succeeded => {}
                    },
                    ReclaimKind::Unlink {
                        truncate,
                        failed_truncate_bytes,
                    } => {
                        if result.is_ok() {
                            if let Some(truncate_id) = truncate
                                && let Some(pending) = self.maintenance.get_mut(&truncate_id)
                            {
                                if let ReclaimKind::Truncate { unlink, .. } = &mut pending.kind {
                                    *unlink = PairedUnlink::Succeeded;
                                }
                                pending.bytes = 0;
                            }
                        } else {
                            // Unlink failed: the surviving file still occupies its shortened
                            // length plus any row bytes from an already-failed truncate.
                            self.used = self
                                .used
                                .saturating_add(reclaim.bytes)
                                .saturating_add(failed_truncate_bytes);
                            if let Some(truncate_id) = truncate
                                && let Some(Reclaim {
                                    kind: ReclaimKind::Truncate { unlink, .. },
                                    ..
                                }) = self.maintenance.get_mut(&truncate_id)
                            {
                                *unlink = PairedUnlink::Failed;
                            }
                        }
                    }
                }
                self.sync_budget();
            }
        }
    }

    fn finish_outbound(
        &mut self,
        id: JobId,
        result: Result<u64>,
        header: Option<Header>,
        shard_packed: Option<crate::shared::packed::ShardPacked>,
        prior_readable: bool,
        events: &mut Vec<StoreEvent>,
    ) {
        let Some(job) = self.outbound.remove(&id) else {
            return;
        };
        if let Ok(bytes) = &result {
            self.outbound_rate.observe(*bytes, job.started.elapsed());
        }
        let pressure = result.as_ref().err().is_some_and(Error::no_space);
        let result = match self.finish_record(
            job.key,
            result.clone(),
            header,
            shard_packed,
            prior_readable,
        ) {
            Ok(()) => result,
            Err(error) => Err(error),
        };
        self.stats.dropped[5] += u64::from(result.is_err() && !pressure);
        self.stats.held[1] += u64::from(pressure);
        events.push(if pressure {
            self.back_off_writes();
            StoreEvent::Deferred {
                checkpoint: job.checkpoint,
                reason: StoreReason::Budget,
            }
        } else {
            StoreEvent::Stored {
                checkpoint: job.checkpoint,
                key: job.key,
                result,
            }
        });
    }

    #[cfg(any(debug_assertions, test))]
    fn assert_disk_accounting(&self) {
        let mut committed_records = 0usize;
        let mut committed_bytes = 0u64;
        let mut reserved_records = 0usize;
        let mut reserved_bytes = 0u64;
        for node in self.index.nodes() {
            if node.ready {
                committed_records += 1;
                committed_bytes += node.location.bytes;
            } else if !node.location.failed && node.location.bytes > 0 {
                reserved_records += 1;
                reserved_bytes += node.location.bytes;
            }
        }
        assert_eq!(self.committed_records, committed_records);
        assert_eq!(self.committed_bytes, committed_bytes);
        assert_eq!(self.reserved_records, reserved_records);
        assert_eq!(self.reserved_bytes, reserved_bytes);
        let mut expected_reclaims: HashMap<PrefixKey, usize> = HashMap::new();
        for reclaim in self.maintenance.values() {
            *expected_reclaims.entry(reclaim.key).or_insert(0) += 1;
        }
        assert_eq!(self.pending_reclaims, expected_reclaims);
    }
}

fn observe_inbound_rate(
    rate: &mut Rate,
    logical_bytes: u64,
    elapsed: Duration,
    rode_preexisting: bool,
) {
    let should_observe = !rode_preexisting
        || (!elapsed.is_zero() && (logical_bytes as f64 / elapsed.as_secs_f64()) < rate.get());
    if should_observe {
        rate.observe(logical_bytes, elapsed);
    }
}

impl HostStore for DiskStore {
    fn reused(&mut self, key: PrefixKey) {
        self.index.touch(&key);
    }

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.stats.lookups += 1;
        let chain = self
            .index
            .lookup_below(history, resident, before, |node| node.ready)?;
        self.stats.hits += 1;
        Some(self.hit(chain))
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        self.store_excluding(checkpoint, None, None)
    }

    fn can_fetch(&self, _hit: &HostHit) -> bool {
        self.inbound.len() < RECORDS_IN_FLIGHT
    }

    fn inbound_in_flight(&self) -> usize {
        self.inbound.len()
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        if hit.key != ticket.key {
            return Err(invalid(
                "inbound ticket names a different key than the host hit",
            ));
        }
        if self.inbound.len() >= RECORDS_IN_FLIGHT {
            return Err(invalid(format!(
                "disk store already has {RECORDS_IN_FLIGHT} inbound records in flight"
            )));
        }
        let chain = hit.chain;
        let plan = self.plan_fetch(&chain)?;
        let pages: usize = plan.iter().map(|segment| segment.pages as usize).sum();
        if pages != ticket.pages.len() || pages != chain.pages {
            return Err(invalid(format!(
                "host record chain supplies {pages} pages; the hit covers {} and the ticket reserved {}",
                chain.pages,
                ticket.pages.len()
            )));
        }
        for (pinned, key) in chain.nodes.iter().enumerate() {
            if let Err(error) = self.index.pin(key) {
                for key in &chain.nodes[..pinned] {
                    let _ = self.index.unpin(key);
                }
                return Err(error);
            }
        }
        let read_nodes: Vec<PrefixKey> = chain
            .nodes
            .iter()
            .zip(&plan)
            .filter(|(_, segment)| segment.pages > 0 || segment.row)
            .map(|(&key, _)| key)
            .collect();
        let rode_preexisting = self
            .inbound
            .values()
            .any(|active| active.read_nodes.iter().any(|node| read_nodes.contains(node)));
        let id = self.next_job();
        let started = Instant::now();
        if let Err(error) = self.transport.fetch(id, plan, &ticket) {
            for key in &chain.nodes {
                let _ = self.index.unpin(key);
            }
            return Err(error);
        }
        let has_pages = pages > 0;
        if has_pages && !rode_preexisting {
            self.inbound_rate.started();
            self.active_inbound_rate.started();
        }
        self.inbound.insert(
            id,
            Inbound {
                key: hit.key,
                nodes: chain.nodes,
                read_nodes,
                logical_bytes: self.layout.record_bytes(chain.pages as u64),
                tokens: chain.consumed_tokens.saturating_sub(chain.resident_tokens),
                started,
                has_pages,
                rode_preexisting,
            },
        );
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        self.poll_write_backoff();
        for key in self.index.expired(|node| !node.pinned()) {
            self.expire(key)?;
        }
        self.reclaim_inputs();
        let mut completed = Vec::new();
        let polled = self.transport.poll(&mut completed);
        for event in completed {
            self.apply(event, events);
        }
        self.flush_announcements();
        self.thin_rows();
        self.maintain();
        polled
    }

    fn stats(&self) -> StoreStats {
        #[cfg(any(debug_assertions, test))]
        self.assert_disk_accounting();
        let pool = self.transport.staged().and_then(Staged::pool);
        let decode = self
            .transport
            .decode_counters()
            .map(|c| *c.lock().unwrap())
            .unwrap_or_default();
        StoreStats {
            decode,
            slots_used: pool.map_or(0, |pool| pool.slot_count() - pool.free_slots()),
            slots_total: pool.map_or(0, SlabPool::slot_count),
            intake_slots: pool.map_or(0, |pool| pool.intake_slots()),
            outbound_in_flight: self.outbound.len(),
            inbound_in_flight: self.inbound.len(),
            disk_records: self.committed_records,
            disk_bytes: self.committed_bytes,
            disk_reserved_records: self.reserved_records,
            disk_reserved_bytes: self.reserved_bytes,
            progress: self.progress(),
            disk_write_backoff: self.retry_after.is_some(),
            outbound_rate: self.outbound_rate.get(),
            inbound_rate: self.inbound_rate.get(),
            active_inbound_rate: self.active_inbound_rate.get(),
            ..self.stats
        }
    }

    fn close(&mut self) -> Result<()> {
        let closed = self.transport.close();
        let mut completed = Vec::new();
        let _ = self.transport.poll(&mut completed);
        let mut events = Vec::new();
        for event in completed {
            self.apply(event, &mut events);
        }
        closed
    }
}

impl crate::store::TierStore for DiskStore {
    fn announce_to(&mut self, announcer: Announcer) {
        self.announce_records(announcer);
    }
    fn pin_export(
        &mut self,
        tier: PoolTier,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        if tier != PoolTier::Nvme {
            return Err(ExportRefusal::NotFound);
        }
        self.pin_export_files(key, begin_tokens, want_row)
    }
    fn set_spill(&mut self, enabled: bool) {
        let enabled = enabled && self.announce.is_some();
        self.stats.progress += u64::from(self.spill != enabled);
        self.spill = enabled;
    }
    fn set_pool_spill_policy(&mut self, policy: Option<crate::store::PoolSpillPolicy>) {
        if self.pool_spill_policy != policy {
            self.pool_spill_policy = policy;
            self.stats.progress += 1;
        }
    }
    fn spill_eligible_pool(&self, key: PrefixKey) -> bool {
        self.index
            .node(&key)
            .is_none_or(|node| self.spill_eligible_pool_node(node))
    }
    fn take_retiring(&mut self) -> Vec<Retiring> {
        std::mem::take(&mut self.retiring)
    }
    fn record_is_packed(&self, key: PrefixKey) -> bool {
        self.index
            .node(&key)
            .is_some_and(|node| node.location.is_packed())
    }
    fn retirement_predecessor(&self, key: PrefixKey, candidates: bool) -> Option<Retiring> {
        let node = self.index.node(&key)?;
        if !node.ready {
            return None;
        }
        Some(Retiring {
            descendant_row: false,
            tier: PoolTier::Nvme,
            capture_role: node.location.header.capture_role(),
            child_paths: node.children(),
            key,
            parent: node.parent,
            ancestor_keys: if candidates {
                self.index.ancestor_keys(&key)
            } else {
                Vec::new()
            },
            bucket: node.bucket,
            tail_pages: node.tail_pages,
            row: node.row
                && !self.index.covered_endpoint(
                    key,
                    node.parent,
                    node.location.header.capture_role(),
                    node.children(),
                    |n| n.ready,
                ),
        })
    }
    fn retired(&mut self, key: PrefixKey, tier: PoolTier, how: Retirement, _: &[Retiring]) {
        if tier == PoolTier::Nvme {
            let _ = DiskStore::retired(self, &key, how);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::poll_until;
    use crate::testing::{Ids, checkpoint, geometry as rank, pattern, test_directory};
    use crate::testing::{StoppedCopier, TestHistory as PrefixHistory};
    use std::{
        cell::RefCell,
        fs,
        io::{Read as _, Seek, SeekFrom, Write as _},
        path::Path,
        rc::Rc,
        time::UNIX_EPOCH,
    };

    pub(super) const IDENTITY: [u8; 32] = [0x5a; 32];
    pub(super) const FINGERPRINT: [u8; 16] = [0xa5; 16];
    pub(super) const PAGE_TOKENS: u64 = 64;
    /// Page record bytes of the test geometry: two 8 KiB planes.
    pub(super) const PAGE_RECORD: u64 = 16384;
    /// Row record bytes of the test geometry: one 4 KiB row.
    pub(super) const ROW_RECORD: u64 = 4096;
    const CREATED: Duration = Duration::from_secs(1_700_000_000);

    pub(super) fn geometry() -> Vec<CacheGeometry> {
        vec![rank(PAGE_TOKENS, &[("k", 8192), ("v", 8192)], 4096)]
    }

    pub(super) fn history(tokens: u64) -> PrefixHistory {
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761))
            .collect();
        history.append(&tokens, &[]).unwrap();
        history
    }

    pub(super) fn header(
        geometry: &[CacheGeometry],
        history: &PrefixHistory,
        consumed: u64,
        parent: Option<u64>,
    ) -> Header {
        let tail = consumed / PAGE_TOKENS - parent.map_or(0, |parent| parent / PAGE_TOKENS);
        Header::new(
            geometry,
            IDENTITY,
            FINGERPRINT,
            history.key_at(consumed).unwrap(),
            parent.map(|parent| history.key_at(parent).unwrap()),
            history.bucket_at(consumed).unwrap(),
            tail as u32,
            UNIX_EPOCH + CREATED,
        )
        .unwrap()
    }

    fn endpoint_header(
        geometry: &[CacheGeometry],
        history: &PrefixHistory,
        consumed: u64,
        parent: Option<u64>,
    ) -> Header {
        header(geometry, history, consumed, parent).with_capture_role(crate::CaptureRole::Endpoint)
    }

    pub(super) fn scanned(directory: &Path, header: Header, age: u64, row: bool) -> Scanned {
        let bytes = if row {
            header.length_with_row()
        } else {
            header.row_segment
        };
        Scanned {
            path: directory.join(record::file_name(&header.key)),
            header,
            row,
            bytes,
            modified: SystemTime::now() - Duration::from_secs(50u64.saturating_sub(age)),
        }
    }

    pub(super) fn pages(range: std::ops::Range<u32>) -> Vec<PageId> {
        range.map(PageId).collect()
    }

    #[derive(Debug)]
    enum Call {
        Empty {
            id: JobId,
            header: Header,
        },
        Store {
            id: JobId,
            header: Header,
            temporary: PathBuf,
            path: PathBuf,
            pages: Vec<PageId>,
            slot: StateSlotId,
        },
        Fetch {
            id: JobId,
            plan: Vec<FetchSegment>,
            ticket: InboundTicket,
        },
        Truncate {
            id: JobId,
            path: PathBuf,
            length: u64,
        },
        Unlink {
            id: JobId,
            path: PathBuf,
        },
    }

    #[derive(Default)]
    struct Log {
        calls: Vec<Call>,
        events: Vec<TransportEvent>,
        closed: bool,
        fail_truncate: bool,
        fail_next_unlink: bool,
        receive_profiles: Vec<[u8; 32]>,
    }

    /// A transport that records what the store asks of it and replies with
    /// whatever events the test queues.
    struct Recorder(Rc<RefCell<Log>>);

    impl Drop for Recorder {
        fn drop(&mut self) {
            let _ = fs::remove_dir(directory());
        }
    }

    impl DiskTransport for Recorder {
        fn store_empty(&mut self, id: JobId, header: Header, _: PathBuf, _: PathBuf) -> Result<()> {
            self.0.borrow_mut().calls.push(Call::Empty { id, header });
            Ok(())
        }

        fn store(
            &mut self,
            id: JobId,
            header: Header,
            temporary: PathBuf,
            path: PathBuf,
            checkpoint: &PublishedCheckpoint,
            _detect: bool,
        ) -> Result<()> {
            let tail = header.tail_pages as usize;
            let pages = checkpoint.chain_pages[checkpoint.chain_pages.len() - tail..].to_vec();
            self.0.borrow_mut().calls.push(Call::Store {
                id,
                header,
                temporary,
                path,
                pages,
                slot: checkpoint.slot,
            });
            Ok(())
        }

        fn fetch(
            &mut self,
            id: JobId,
            plan: Vec<FetchSegment>,
            ticket: &InboundTicket,
        ) -> Result<()> {
            self.0.borrow_mut().calls.push(Call::Fetch {
                id,
                plan,
                ticket: ticket.clone(),
            });
            Ok(())
        }

        fn truncate(&mut self, id: JobId, path: PathBuf, length: u64) -> Result<()> {
            self.0
                .borrow_mut()
                .calls
                .push(Call::Truncate { id, path, length });
            if self.0.borrow().fail_truncate {
                return Err(invalid("truncate submission failed"));
            }
            Ok(())
        }

        fn unlink(&mut self, id: JobId, path: PathBuf) -> Result<()> {
            self.0.borrow_mut().calls.push(Call::Unlink { id, path });
            let mut log = self.0.borrow_mut();
            if log.fail_next_unlink {
                log.fail_next_unlink = false;
                return Err(invalid("unlink submission failed"));
            }
            Ok(())
        }

        fn poll(&mut self, events: &mut Vec<TransportEvent>) -> Result<()> {
            events.append(&mut self.0.borrow_mut().events);
            Ok(())
        }

        fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
            self.0.borrow().receive_profiles.clone()
        }

        fn close(&mut self) -> Result<()> {
            self.0.borrow_mut().closed = true;
            Ok(())
        }
    }

    fn directory() -> PathBuf {
        std::env::temp_dir().join(format!(
            "flare-disk-store-mock-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    fn store_with(scanned: Vec<Scanned>, limit: u64) -> (DiskStore, Rc<RefCell<Log>>) {
        store_with_profiles(scanned, limit, Vec::new())
    }

    fn store_with_profiles(
        scanned: Vec<Scanned>,
        limit: u64,
        receive_profiles: Vec<[u8; 32]>,
    ) -> (DiskStore, Rc<RefCell<Log>>) {
        let log = Rc::new(RefCell::new(Log {
            receive_profiles,
            ..Log::default()
        }));
        let store = DiskStore::new(
            crate::testing::directory_lock(&directory()).unwrap(),
            IDENTITY,
            FINGERPRINT,
            limit,
            geometry(),
            scanned,
            Box::new(Recorder(log.clone())),
        )
        .unwrap();
        (store, log)
    }

    #[test]
    fn pressure_thinning_keeps_recovered_roots_branches_and_both_leaves() {
        let full = history(256);
        let headers = [
            endpoint_header(&geometry(), &full, 64, None),
            endpoint_header(&geometry(), &full, 128, Some(64)),
            endpoint_header(&geometry(), &full, 192, Some(128)),
            endpoint_header(&geometry(), &full, 256, Some(128)),
        ];
        let records = headers
            .iter()
            .enumerate()
            .map(|(i, h)| scanned(&directory(), h.clone(), i as u64, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.set_limit(store.used());
        store.thin_rows();
        assert!(store.index.nodes().all(|n| n.row));
        assert!(log.borrow().calls.is_empty());
    }

    #[test]
    fn parent_rows_survive_headroom_and_pressure_reclaims_in_access_order() {
        let full = history(5 * PAGE_TOKENS);
        let headers: Vec<_> = (1..=5)
            .map(|turn| {
                endpoint_header(
                    &geometry(),
                    &full,
                    turn * PAGE_TOKENS,
                    (turn > 1).then(|| (turn - 1) * PAGE_TOKENS),
                )
            })
            .collect();
        let records = headers
            .iter()
            .enumerate()
            .map(|(age, h)| scanned(&directory(), h.clone(), age as u64, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        let used = store.used();
        store.set_limit(used + 2 * ROW_RECORD + 1);
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.index.nodes().all(|node| node.row));
        assert!(log.borrow().calls.is_empty());

        store.reused(headers[1].key);
        store.index.pin(&headers[2].key).unwrap();
        store.set_limit(used + 2 * ROW_RECORD);
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.index[&headers[1].key].row);
        assert!(store.index[&headers[2].key].row);
        assert!(!store.index[&headers[3].key].row);
        assert_eq!(store.stats().rows_thinned, [0, 1]);
        assert_eq!(store.used(), used - ROW_RECORD);

        store.index.unpin(&headers[2].key).unwrap();
        assert!(store.make_room(3 * ROW_RECORD + 1).unwrap());
        assert!(!store.index[&headers[2].key].row);
        assert!(store.index[&headers[1].key].row);
        assert!(store.index[&headers[0].key].row && store.index[&headers[4].key].row);
        assert_eq!(store.index.len(), headers.len());
        assert_eq!(store.stats().rows_thinned, [0, 2]);
        assert!(matches!(log.borrow().calls.as_slice(),
            [Call::Truncate { path: first, .. }, Call::Truncate { path: second, .. }]
                if *first == store.record(&headers[3].key).unwrap().path
                && *second == store.record(&headers[2].key).unwrap().path));
    }

    #[test]
    fn maintenance_reclaims_parent_rows_before_retiring_leaves() {
        let full = history(66 * PAGE_TOKENS);
        let headers = [
            endpoint_header(&geometry(), &full, 64 * PAGE_TOKENS, None),
            endpoint_header(&geometry(), &full, 65 * PAGE_TOKENS, Some(64 * PAGE_TOKENS)),
            endpoint_header(&geometry(), &full, 66 * PAGE_TOKENS, Some(65 * PAGE_TOKENS)),
        ];
        let records = headers
            .iter()
            .enumerate()
            .map(|(age, h)| scanned(&directory(), h.clone(), age as u64, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.set_limit(store.used() * 10 / 9 - ROW_RECORD / 2);
        let target = crate::store::headroom(store.limit, store.largest);
        assert!(store.free_retention_bytes() > 2 * ROW_RECORD);
        assert!(store.free_retention_bytes() < target);
        assert!(store.free_retention_bytes() + ROW_RECORD > target);
        let _announcer = announced(&mut store);
        store.set_spill(true);
        store.poll(&mut Vec::new()).unwrap();
        assert!(!store.index[&headers[1].key].row);
        assert!(store.take_retiring().is_empty());
        assert!(store.held.is_empty());
        assert_eq!(store.index.len(), headers.len());
        assert!(store.index[&headers[2].key].row);
        assert!(matches!(log.borrow().calls.as_slice(),
            [Call::Truncate { length, .. }] if *length == headers[1].row_segment));
    }

    #[test]
    fn thinning_queue_keeps_only_resident_records_after_removal_and_eviction() {
        for removal in ["expire", "evict", "discard", "retire"] {
            let (mut store, _) = store_with(Vec::new(), 1 << 30);
            let _announcer = announced(&mut store);
            for salt in 1..=64 {
                let mut full = PrefixHistory::new(IDENTITY);
                full.append(&vec![salt; 192], &[]).unwrap();
                let headers = [
                    header(&geometry(), &full, 64, None),
                    header(&geometry(), &full, 128, Some(64)),
                    header(&geometry(), &full, 192, Some(128)),
                ];
                for header in &headers {
                    assert!(
                        store
                            .reserve_capture(
                                header.key,
                                header.parent,
                                header.bucket,
                                header.tail_pages as usize,
                                true,
                                true,
                                crate::CaptureRole::Endpoint,
                            )
                            .unwrap()
                            .is_some()
                    );
                    store
                        .commit_record(header.key, Ok(header.length_with_row()), None)
                        .unwrap();
                }
                assert!(store.thinning.contains(&headers[1].key));
                for header in headers.iter().rev() {
                    match removal {
                        "expire" => store.expire(header.key).unwrap(),
                        "evict" => {
                            let Some(Eviction::Leaves(nodes)) =
                                store.index.evict(false, |_| true, |_| false)
                            else {
                                panic!("the chain must have an evictable leaf");
                            };
                            for node in nodes {
                                store.unlink(node).unwrap();
                            }
                        }
                        "discard" => {
                            store.index.pin(&header.key).unwrap();
                            store.discard(&header.key).unwrap();
                        }
                        "retire" => {
                            store.flush_announcements();
                            assert!(store.retire_for(store.limit));
                            assert_eq!(store.take_retiring()[0].key, header.key);
                            store.retired(&header.key, Retirement::Moved).unwrap();
                        }
                        _ => unreachable!(),
                    }
                    assert!(
                        store.thinning.iter().all(|key| store.index.contains(key)),
                        "stale thinning keys after chain {salt}, removal={removal}"
                    );
                    assert!(store.thinning.len() <= store.index.len());
                }
                assert!(store.index.is_empty());
                assert!(store.thinning.is_empty());
            }
        }
    }

    #[test]
    fn recovered_message_and_anchor_rows_survive_a_same_page_endpoint() {
        let full = history(256);
        let records: Vec<_> = [
            endpoint_header(&geometry(), &full, 32, None),
            header(&geometry(), &full, 64, Some(32)),
            header(&geometry(), &full, 128, Some(64))
                .with_capture_role(crate::CaptureRole::Message),
            header(&geometry(), &full, 130, Some(128))
                .with_capture_role(crate::CaptureRole::Anchor),
            endpoint_header(&geometry(), &full, 192, Some(130)),
        ]
        .into_iter()
        .map(|h| scanned(&directory(), h, 0, true))
        .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.thin_rows();
        let endpoint = checkpoint(
            &mut Ids::new(),
            &full,
            134,
            Some(130),
            pages(0..2),
            0,
            StateSlotId(1),
        );
        assert_eq!(store.store(&endpoint).unwrap(), StoreOutcome::Queued);
        let (id, header) = match log.borrow().calls.as_slice() {
            [Call::Empty { id, header }] => (*id, header.clone()),
            calls => panic!("expected a header-only link, got {calls:?}"),
        };
        complete(
            &log,
            TransportEvent::Stored {
                id,
                result: Ok(header.length(false)),
                header: None,
            },
            &mut store,
        );
        assert_eq!(store.store(&endpoint).unwrap(), StoreOutcome::Present);
        store.set_limit(store.used());
        store.thin_rows();
        for tokens in [32, 64, 128, 130, 192] {
            assert!(store.index[&full.key_at(tokens).unwrap()].row);
        }
        assert!(!store.index[&endpoint.key].row);
        assert_eq!(store.lookup(&full, 0, 135).unwrap().consumed_tokens, 130);
    }

    #[test]
    fn a_covered_endpoint_uses_its_held_ancestors_row() {
        // The Message at 128 holds a row. The prompt-end Endpoint at 130 was never stored.
        // The terminal Endpoint at 134 shares their page, so the Message covers it, and
        // its record must hang under the Message with no row of its own.
        let full = history(256);
        let records: Vec<_> = [
            endpoint_header(&geometry(), &full, 32, None),
            header(&geometry(), &full, 64, Some(32)),
            header(&geometry(), &full, 128, Some(64))
                .with_capture_role(crate::CaptureRole::Message),
        ]
        .into_iter()
        .map(|h| scanned(&directory(), h, 0, true))
        .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        let message = full.key_at(128).unwrap();
        let mut endpoint = checkpoint(
            &mut Ids::new(),
            &full,
            134,
            Some(130),
            pages(0..2),
            0,
            StateSlotId(1),
        );
        endpoint.ancestors = vec![full.key_at(130).unwrap(), message];
        let (parent, tail) = store.plan_record(&endpoint);
        assert_eq!(parent, Some(message));
        assert!(tail.is_empty());
        assert!(store.covered_endpoint(&endpoint, |n| n.ready));
        assert_eq!(store.store(&endpoint).unwrap(), StoreOutcome::Queued);
        let (id, header) = match log.borrow().calls.as_slice() {
            [Call::Empty { id, header }] => (*id, header.clone()),
            calls => panic!("expected a header-only link, got {calls:?}"),
        };
        assert_eq!(header.parent, Some(message));
        complete(
            &log,
            TransportEvent::Stored {
                id,
                result: Ok(header.length(false)),
                header: None,
            },
            &mut store,
        );
        let node = &store.index[&endpoint.key];
        assert_eq!(node.parent, Some(message));
        assert_eq!(node.published_ancestors, [full.key_at(130).unwrap()]);
        assert!(!node.row);
        // Without any ancestor the disk keeps a root and its row.
        let mut lone = endpoint.clone();
        lone.key = full.key_at(135).unwrap();
        lone.ancestors.clear();
        lone.tail_pages = lone.chain_pages.len();
        assert_eq!(store.plan_record(&lone).0, None);
        assert!(!store.covered_endpoint(&lone, |n| n.ready));
    }

    #[test]
    fn recovered_linear_chain_thins_and_reannounces_its_interior() {
        let full = history(192);
        let headers = [
            endpoint_header(&geometry(), &full, 64, None),
            endpoint_header(&geometry(), &full, 128, Some(64)),
            endpoint_header(&geometry(), &full, 192, Some(128)),
        ];
        let records = headers
            .iter()
            .map(|h| scanned(&directory(), h.clone(), 0, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.set_limit(store.used() + 2 * ROW_RECORD);
        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_records(announcer.clone());
        let initial = announcer.take_batch(32).unwrap();
        assert_eq!(initial.len(), 3);
        let parent = &headers[1];
        store.index.pin(&parent.key).unwrap();
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.index[&parent.key].row);
        assert!(log.borrow().calls.is_empty());
        store.index.unpin(&parent.key).unwrap();
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.index[&headers[0].key].row && store.index[&headers[2].key].row);
        assert!(!store.index[&parent.key].row);
        assert_eq!(store.stats().rows_thinned, [0, 1]);
        assert!(matches!(
            log.borrow().calls.as_slice(),
            [Call::Truncate { length, .. }] if *length == parent.row_segment
        ));
        log.borrow_mut().events.push(TransportEvent::Truncated {
            id: JobId(1),
            result: Ok(()),
        });
        store.poll(&mut Vec::new()).unwrap();
        let notices = announcer.take_batch(32).unwrap();
        assert!(
            matches!(notices.as_slice(), [crate::pool::Notice::Saved(entry)]
            if entry.key == parent.key && !entry.row && entry.tier == PoolTier::Nvme)
        );
        assert!(matches!(
            store.pin_export_files(parent.key, 0, true),
            Err(ExportRefusal::ChainGap)
        ));
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.stats().rows_thinned, [0, 1]);
    }

    #[test]
    fn recovered_row_thinning_waits_for_maintenance_completions() {
        let maintenance_limit = crate::shard::BACKLOG / 2;
        let records = 200;
        let full = history(records * PAGE_TOKENS);
        let headers: Vec<_> = (1..=records)
            .map(|i| {
                endpoint_header(
                    &geometry(),
                    &full,
                    i * PAGE_TOKENS,
                    (i > 1).then(|| (i - 1) * PAGE_TOKENS),
                )
            })
            .collect();
        let recovered = headers
            .iter()
            .map(|header| scanned(&directory(), header.clone(), 0, true))
            .collect();
        let (mut store, log) = store_with(recovered, 1 << 30);
        store.set_limit(store.used() - (records - 2) * ROW_RECORD);
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.maintenance.len(), maintenance_limit);
        assert_eq!(log.borrow().calls.len(), maintenance_limit);
        assert_eq!(store.stats().rows_thinned[1], maintenance_limit as u64);
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(log.borrow().calls.len(), maintenance_limit);
        assert_eq!(store.stats().rows_thinned[1], maintenance_limit as u64);
        let id = *store.maintenance.keys().next().unwrap();
        log.borrow_mut()
            .events
            .push(TransportEvent::Truncated { id, result: Ok(()) });
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.maintenance.len(), maintenance_limit);
        assert_eq!(log.borrow().calls.len(), maintenance_limit + 1);
        for _ in 0..records {
            log.borrow_mut().events.extend(
                store
                    .maintenance
                    .keys()
                    .map(|&id| TransportEvent::Truncated { id, result: Ok(()) }),
            );
            store.poll(&mut Vec::new()).unwrap();
            assert!(store.maintenance.len() <= maintenance_limit);
            if store.thinning.is_empty() && store.maintenance.is_empty() {
                break;
            }
        }
        assert!(store.thinning.is_empty());
        assert!(store.maintenance.is_empty());
        assert_eq!(log.borrow().calls.len() as u64, records - 2);
        assert_eq!(store.stats().rows_thinned[1], records - 2);
        assert_eq!(
            store.used(),
            headers.iter().map(|header| header.row_segment).sum::<u64>() + 2 * ROW_RECORD
        );
        for (i, header) in headers.iter().enumerate() {
            assert_eq!(
                store.index[&header.key].row,
                i == 0 || i == headers.len() - 1
            );
        }
    }

    #[test]
    fn thinning_submission_failure_rolls_back_bytes_and_preserves_poll_events() {
        let full = history(192);
        let headers = [
            endpoint_header(&geometry(), &full, 64, None),
            endpoint_header(&geometry(), &full, 128, Some(64)),
            endpoint_header(&geometry(), &full, 192, Some(128)),
        ];
        let records = headers
            .iter()
            .map(|h| scanned(&directory(), h.clone(), 0, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.set_limit(store.used() + 2 * ROW_RECORD);
        let used = store.used();
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit.clone(),
                InboundTicket {
                    key: hit.key,
                    pages: pages(10..13),
                    slot: StateSlotId(1),
                },
            )
            .unwrap();
        log.borrow_mut().fail_truncate = true;
        log.borrow_mut().events.push(TransportEvent::Fetched {
            id: JobId(1),
            result: Ok(hit.bytes),
            excluded_wait: Duration::ZERO,
        });
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { result: Ok(_), .. }]
        ));
        assert!(store.index[&headers[1].key].row);
        assert_eq!(
            store
                .lookup(&full, 0, headers[2].key.consumed_tokens)
                .unwrap()
                .key,
            headers[1].key
        );
        assert_eq!(
            store.record(&headers[1].key).unwrap().bytes,
            headers[1].length_with_row()
        );
        assert_eq!(store.used(), used);
        assert!(store.maintenance.is_empty());
        assert_eq!(store.stats().dropped[5], 0);
        assert_eq!(store.stats().rows_thinned, [0, 0]);
    }

    #[test]
    fn disk_pressure_keeps_the_last_row_under_a_covered_tip() {
        let full = history(192);
        let root = endpoint_header(&geometry(), &full, 64, None);
        let parent = endpoint_header(&geometry(), &full, 128, Some(64));
        let tip = endpoint_header(&geometry(), &full, 134, Some(128));
        let records = [(&root, true), (&parent, true), (&tip, false)]
            .into_iter()
            .map(|(h, row)| scanned(&directory(), h.clone(), 0, row))
            .collect();
        let (mut store, _) = store_with(records, 1 << 30);
        store.thin_rows_for(u64::MAX);
        assert!(store.index[&parent.key].row);
        assert_eq!(store.lookup(&full, 0, u64::MAX).unwrap().key, parent.key);
    }

    #[test]
    fn deferred_thinning_does_not_count_an_uncommitted_replacement_child() {
        let full = history(192);
        let root = endpoint_header(&geometry(), &full, 64, None);
        let parent = endpoint_header(&geometry(), &full, 128, Some(64));
        let child = endpoint_header(&geometry(), &full, 192, Some(128));
        let records = [&root, &parent, &child]
            .into_iter()
            .map(|h| scanned(&directory(), h.clone(), 0, true))
            .collect();
        let (mut store, log) = store_with(records, 1 << 30);
        store.set_limit(store.used() + 2 * ROW_RECORD);
        store.index.pin(&parent.key).unwrap();
        store.poll(&mut Vec::new()).unwrap();
        store.expire(child.key).unwrap();
        let unlink_id = *store.maintenance.keys().next().unwrap();
        complete(
            &log,
            TransportEvent::Unlinked {
                id: unlink_id,
                result: Ok(()),
            },
            &mut store,
        );
        store
            .reserve_capture(
                child.key,
                Some(parent.key),
                child.bucket,
                1,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        store.index.unpin(&parent.key).unwrap();
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.index[&parent.key].row);
        assert!(
            log.borrow()
                .calls
                .iter()
                .all(|call| !matches!(call, Call::Truncate { .. }))
        );
        store
            .commit_record(child.key, Err(invalid("write failed")), None)
            .unwrap();
        assert!(store.index[&parent.key].row);
        assert_eq!(store.index[&parent.key].children(), 0);
        assert_eq!(store.stats().rows_thinned, [0, 0]);
    }

    #[test]
    fn partial_row_replacement_failure_invalidates_ancestry_until_reclaimed() {
        for has_child in [false, true] {
            let full = history(1000);
            let root = header(&geometry(), &full, 128, None);
            let child = header(&geometry(), &full, 256, Some(128));
            let mut records = vec![scanned(&directory(), root.clone(), 0, false)];
            if has_child {
                records.push(scanned(&directory(), child.clone(), 1, true));
            }
            let (mut store, log) = store_with(records, 1 << 30);
            let original = store.used();
            let mut ids = Ids::new();
            let publication =
                checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
            assert_eq!(store.store(&publication).unwrap(), StoreOutcome::Queued);
            let events = complete(
                &log,
                TransportEvent::StoreInvalidated {
                    id: JobId(1),
                    error: invalid("rank 1: disk full"),
                },
                &mut store,
            );
            assert!(matches!(
                &events[..],
                [StoreEvent::Stored { result: Err(_), .. }]
            ));
            assert!(store.lookup(&full, 0, u64::MAX).is_none());
            assert_eq!(store.stats().store_failed, 1);
            assert_eq!(store.stats().row_refills, 0);
            assert_eq!(store.stats().outbound_in_flight, 0);
            if has_child {
                let node = store.index.node(&root.key).unwrap();
                assert!(!node.ready && !node.row && !node.pinned());
                assert_eq!(node.children(), 1);
                assert_eq!(store.used(), original + ROW_RECORD);
                assert_eq!(store.index.node(&child.key).unwrap().parent, Some(root.key));
                // A GPU-resident ancestor still supplies a valid prefix for the child's tail.
                assert_eq!(store.lookup(&full, 128, u64::MAX).unwrap().key, child.key);
                assert!(store.make_room(store.limit()).unwrap());
            }
            assert!(store.index.is_empty());
            assert_eq!(store.used(), 0);
            let unlinks: Vec<_> = log
                .borrow()
                .calls
                .iter()
                .filter_map(|call| match call {
                    Call::Unlink { id, path } => Some((*id, path.clone())),
                    _ => None,
                })
                .collect();
            assert_eq!(unlinks.len(), if has_child { 2 } else { 1 });
            for (id, _) in unlinks {
                complete(
                    &log,
                    TransportEvent::Unlinked { id, result: Ok(()) },
                    &mut store,
                );
            }
            assert!(store.maintenance.is_empty());
            assert_eq!(store.used(), 0);
        }
    }

    #[test]
    fn compacted_row_replacement_preserves_links_and_rolls_back_failure() {
        for success in [false, true] {
            let full = history(1000);
            let root = header(&geometry(), &full, 128, None);
            let compacted = header(&geometry(), &full, 512, Some(128));
            let child = header(&geometry(), &full, 768, Some(512));
            let records = vec![
                scanned(&directory(), root.clone(), 0, true),
                scanned(&directory(), compacted.clone(), 1, false),
                scanned(&directory(), child.clone(), 2, true),
            ];
            let (mut store, log) = store_with(records, 1 << 30);
            let original = store.used();
            let mut ids = Ids::new();
            // The GPU has a different parent: the stored parent determines the rewrite tail.
            let publication =
                checkpoint(&mut ids, &full, 512, None, pages(0..8), 8, StateSlotId(3));
            assert_eq!(store.store(&publication).unwrap(), StoreOutcome::Queued);
            let node = store.index.node(&compacted.key).unwrap();
            assert!(!node.ready && !node.row && node.pinned());
            assert_eq!(node.parent, Some(root.key));
            assert_eq!(node.children(), 1);
            assert_eq!(store.used(), original + compacted.length_with_row());
            match &log.borrow().calls[0] {
                Call::Store {
                    header,
                    pages: copied,
                    ..
                } => {
                    assert_eq!(header.parent, Some(root.key));
                    assert_eq!(copied, &pages(2..8));
                }
                other => panic!("unexpected call {other:?}"),
            }
            store.apply(
                TransportEvent::Stored {
                    header: None,
                    id: JobId(1),
                    result: if success {
                        Ok(compacted.length_with_row())
                    } else {
                        Err(invalid("write failed"))
                    },
                },
                &mut Vec::new(),
            );
            let node = store.index.node(&compacted.key).unwrap();
            assert!(node.ready && !node.pinned());
            assert_eq!(node.row, success);
            assert_eq!(node.children(), 1);
            assert_eq!(
                store.index.node(&child.key).unwrap().parent,
                Some(compacted.key)
            );
            assert_eq!(
                store.used(),
                original + if success { ROW_RECORD } else { 0 }
            );
            assert_eq!(store.stats().row_refills, u64::from(success));
            store.poll(&mut Vec::new()).unwrap();
            assert_eq!(store.index[&compacted.key].row, success);
            assert_eq!(store.stats().rows_thinned, [0, 0]);
            assert_eq!(log.borrow().calls.len(), 1);
            assert!(store.lookup(&full, 0, u64::MAX).is_some());
        }
    }

    #[test]
    fn disk_store_keeps_exclusive_directory_ownership_until_drop() {
        let (mut store, _) = store_with(Vec::new(), 1 << 30);
        assert!(crate::testing::directory_lock(store.directory()).is_err());
        store.close().unwrap();
        assert!(crate::testing::directory_lock(store.directory()).is_err());
        let path = store.directory().to_owned();
        drop(store);
        let reopened = crate::testing::directory_lock(&path).unwrap();
        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn feasible_ancestor_row_compaction_is_not_oversize() {
        let full = history(192);
        let root = endpoint_header(&geometry(), &full, 1, None);
        let interior = endpoint_header(&geometry(), &full, 64, Some(1));
        let parent = endpoint_header(&geometry(), &full, 128, Some(64));
        let leaf = endpoint_header(&geometry(), &full, 192, Some(128));
        let limit = root.length_with_row()
            + interior.row_segment
            + parent.length_with_row()
            + leaf.length_with_row();
        let (mut store, _) = store_with(
            vec![
                scanned(&directory(), root.clone(), 3, true),
                scanned(&directory(), interior.clone(), 0, true),
                scanned(&directory(), parent.clone(), 1, true),
            ],
            limit,
        );
        let record = checkpoint(
            &mut Ids::new(),
            &full,
            192,
            Some(128),
            pages(0..3),
            1,
            StateSlotId(0),
        );
        assert_eq!(store.store(&record).unwrap(), StoreOutcome::Queued);
        assert!(store.index[&root.key].row);
        assert!(!store.index.node(&interior.key).unwrap().row);
        assert!(store.index.node(&parent.key).unwrap().row);

        drop(store);
        let message = interior.with_capture_role(crate::CaptureRole::Message);
        let (mut store, log) = store_with(
            vec![
                scanned(&directory(), root, 3, true),
                scanned(&directory(), message, 0, true),
                scanned(&directory(), parent, 1, true),
            ],
            limit,
        );
        assert_eq!(store.store(&record).unwrap(), StoreOutcome::Oversize);
        assert!(log.borrow().calls.is_empty());
    }

    #[test]
    fn filesystem_full_defers_a_disk_only_copy_after_drain() {
        let full = history(64);
        let record = checkpoint(
            &mut Ids::new(),
            &full,
            64,
            None,
            vec![PageId(0)],
            1,
            StateSlotId(0),
        );
        let (mut store, _) = store_with(Vec::new(), 1 << 30);
        let t0 = Instant::now();
        store.test_now = Some(t0);
        assert_eq!(store.store(&record).unwrap(), StoreOutcome::Queued);
        let id = *store.outbound.keys().next().unwrap();
        let mut events = Vec::new();
        store.apply(
            TransportEvent::Stored {
                header: None,
                id,
                result: Err(Error::caused_by(
                    "disk full",
                    std::io::Error::from(std::io::ErrorKind::StorageFull),
                )),
            },
            &mut events,
        );
        assert!(
            matches!(&events[..], [StoreEvent::Deferred { checkpoint, reason: StoreReason::Budget }] if *checkpoint == record.id)
        );
        assert!(store.outbound.is_empty());
        assert_eq!(store.stats().dropped, [0; 8]);
        assert_eq!(store.stats().held[1], 1);
        assert!(!store.index.contains(&record.key));
        assert!(store.stats().disk_write_backoff);
        let progress_before = store.stats().progress;
        store.test_now = Some(t0 + Duration::from_millis(49));
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.stats().disk_write_backoff);
        assert_eq!(store.stats().progress, progress_before);
        store.test_now = Some(t0 + Duration::from_millis(50));
        store.poll(&mut Vec::new()).unwrap();
        assert!(!store.stats().disk_write_backoff);
        assert_eq!(store.stats().progress, progress_before + 1);
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.stats().progress, progress_before + 1);
    }

    #[test]
    fn backoff_blocks_fresh_and_reoffered_streamed_captures_without_eviction_or_sliding_timer() {
        let mut ids = Ids::new();
        let committed_history = history(64);
        let committed_header = header(&geometry(), &committed_history, 64, None);
        let committed_bytes = committed_header.length_with_row();
        // Budget fits two 64-token records (the committed record + one new record) so a third
        // capture would normally force make_room() eviction of the committed record.
        let (mut store, _) = store_with(
            vec![scanned(&directory(), committed_header, 0, true)],
            committed_bytes * 2,
        );
        let t0 = Instant::now();
        store.test_now = Some(t0);

        let mut h1 = PrefixHistory::new(IDENTITY);
        h1.append(&(1000..1064).collect::<Vec<_>>(), &[]).unwrap();
        let failed = checkpoint(&mut ids, &h1, 64, None, vec![PageId(1)], 1, StateSlotId(1));
        assert_eq!(store.store(&failed).unwrap(), StoreOutcome::Queued);
        let id = *store.outbound.keys().next().unwrap();
        let mut events = Vec::new();
        store.apply(
            TransportEvent::Stored {
                header: None,
                id,
                result: Err(Error::caused_by(
                    "disk full",
                    std::io::Error::from(std::io::ErrorKind::StorageFull),
                )),
            },
            &mut events,
        );
        let retry_at = store.retry_after.expect("ENOSPC must arm retry_after");
        assert_eq!(store.stats().disk_records, 1);

        // Advance partway through the 50 ms backoff: both a fresh streamed capture and a
        // reoffer of the failed capture must defer immediately with Budget without issuing
        // disk writes, evicting the committed record, or sliding retry_after forward.
        store.test_now = Some(t0 + Duration::from_millis(25));
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(&(2000..2128).collect::<Vec<_>>(), &[]).unwrap();
        let fresh_big = checkpoint(
            &mut ids,
            &h2,
            128,
            None,
            vec![PageId(2), PageId(3)],
            2,
            StateSlotId(2),
        );
        let skipped_before = store.stats().store_skipped;
        assert_eq!(
            store.store(&fresh_big).unwrap(),
            StoreOutcome::Retry(StoreReason::Budget)
        );
        assert_eq!(
            store.store(&failed).unwrap(),
            StoreOutcome::Retry(StoreReason::Budget)
        );
        assert!(store.outbound.is_empty());
        assert_eq!(store.stats().disk_records, 1);
        assert_eq!(store.retry_after, Some(retry_at));
        assert_eq!(store.stats().store_skipped, skipped_before + 2);

        // Once backoff expires and poll() clears retry_after, streamed admission resumes.
        store.test_now = Some(t0 + Duration::from_millis(50));
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.retry_after, None);
        assert_eq!(store.store(&failed).unwrap(), StoreOutcome::Queued);
    }

    #[test]
    fn a_full_local_tier_keeps_every_record_until_one_is_needed() {
        let full = history(1000);
        let headers: Vec<_> = (1..=3)
            .map(|n| header(&geometry(), &full, n * 64, None))
            .collect();
        let limit: u64 = headers.iter().map(Header::length_with_row).sum();
        let records = headers
            .iter()
            .enumerate()
            .map(|(i, h)| scanned(&directory(), h.clone(), i as u64, true))
            .collect();
        let (mut store, _log) = store_with(records, limit);
        let _announcer = announced(&mut store);
        // Local mode never sets spill: no proactive demotion, however full the tier.
        store.maintain();
        assert!(store.take_retiring().is_empty());
        assert!(store.maintenance.is_empty());
        assert_eq!(store.stats().disk_records, 3);
        // With the pool ready the same tier does demote ahead of need.
        store.set_spill(true);
        store.maintain();
        assert!(!store.take_retiring().is_empty());
    }

    #[test]
    fn pending_unlinks_are_included_in_proactive_headroom() {
        let full = history(1000);
        let headers: Vec<_> = (1..=3)
            .map(|n| header(&geometry(), &full, n * 64, None))
            .collect();
        let limit: u64 = headers.iter().map(Header::length_with_row).sum();
        let records = headers
            .iter()
            .enumerate()
            .map(|(i, h)| scanned(&directory(), h.clone(), i as u64, true))
            .collect();
        let (mut store, log) = store_with(records, limit);
        let budget = super::super::input::DiskBudget::new(limit, limit);
        store.share_budget(budget);
        let _announcer = announced(&mut store);
        store.set_spill(true);
        store.maintain();
        let first = store.take_retiring();
        assert!(!first.is_empty());
        for r in first {
            store.retired(&r.key, Retirement::Moved).unwrap();
        }
        let pending = store.pending_bytes();
        assert!(pending > 0);
        store.maintain();
        let next = store.take_retiring();
        assert!(!next.is_empty(), "pending maintenance advances retirement");
        for r in next {
            store.retired(&r.key, Retirement::Moved).unwrap();
        }
        let id = *store.maintenance.keys().next().unwrap();
        complete(
            &log,
            TransportEvent::Unlinked { id, result: Ok(()) },
            &mut store,
        );
        let candidate = checkpoint(
            &mut Ids::new(),
            &full,
            64,
            None,
            vec![PageId(0)],
            1,
            StateSlotId(0),
        );
        let key = PrefixKey {
            digest: [93; 16],
            ..candidate.key
        };
        assert!(store.pending_bytes() > 0);
        assert!(
            store
                .reserve_capture(
                    key,
                    None,
                    candidate.bucket,
                    1,
                    true,
                    true,
                    crate::CaptureRole::Endpoint
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn shared_disk_budget_keeps_maintenance_bytes_until_success() {
        let history = history(700);
        let header = header(&geometry(), &history, 700, None);
        let bytes = header.length_with_row();
        let (mut store, log) =
            store_with(vec![scanned(&directory(), header.clone(), 0, true)], bytes);
        let budget = super::super::input::DiskBudget::new(bytes, bytes);
        store.share_budget(budget.clone());
        let nodes = store.index.remove(&header.key, |_| false).unwrap();
        for node in nodes {
            store.unlink(node).unwrap();
        }
        assert_eq!(store.used(), 0);
        assert!(!budget.reserve_checkpoint(1));
        let id = *store.maintenance.keys().next().unwrap();
        complete(
            &log,
            TransportEvent::Unlinked {
                id,
                result: Err(invalid("unlink refused")),
            },
            &mut store,
        );
        assert_eq!(store.used(), bytes);
        assert!(!budget.reserve_checkpoint(1));
        drop(store);

        let (mut store, log) =
            store_with(vec![scanned(&directory(), header.clone(), 0, true)], bytes);
        let budget = super::super::input::DiskBudget::new(bytes, bytes);
        store.share_budget(budget.clone());
        let nodes = store.index.remove(&header.key, |_| false).unwrap();
        for node in nodes {
            store.unlink(node).unwrap();
        }
        let id = *store.maintenance.keys().next().unwrap();
        complete(
            &log,
            TransportEvent::Unlinked { id, result: Ok(()) },
            &mut store,
        );
        assert!(budget.reserve_checkpoint(bytes));
    }

    fn complete(
        log: &Rc<RefCell<Log>>,
        event: TransportEvent,
        store: &mut DiskStore,
    ) -> Vec<StoreEvent> {
        log.borrow_mut().events.push(event);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        events
    }

    fn unlinked(log: &Rc<RefCell<Log>>) -> Vec<PathBuf> {
        log.borrow()
            .calls
            .iter()
            .filter_map(|call| match call {
                Call::Unlink { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn startup_pressure_keeps_the_last_row_above_a_page_only_leaf() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = endpoint_header(&geometry, &full, 700, None);
        let child = endpoint_header(&geometry, &full, 1300, Some(700));
        let leaf = endpoint_header(&geometry, &full, 1990, Some(1300));
        let mut branch = history(1300);
        branch.append(&[5; 100], &[]).unwrap();
        let sibling = endpoint_header(&geometry, &branch, 1400, Some(1300));
        assert_eq!(
            (
                root.tail_pages,
                child.tail_pages,
                sibling.tail_pages,
                leaf.tail_pages
            ),
            (10, 10, 1, 11)
        );
        let records = vec![
            scanned(&directory, root.clone(), 30, true),
            scanned(&directory, child.clone(), 10, true),
            scanned(&directory, sibling.clone(), 0, true),
            scanned(&directory, leaf.clone(), 20, false),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, total);
        assert_eq!(store.used(), total);
        assert_eq!(store.index().len(), 4);
        assert!(store.index().node(&root.key).unwrap().ready);
        assert!(!store.index().node(&leaf.key).unwrap().row);
        assert_eq!(store.record(&leaf.key).unwrap().bytes, leaf.row_segment);
        assert_eq!(
            store.record(&leaf.key).unwrap().path,
            directory.join(record::file_name(&leaf.key))
        );
        let stats = store.stats();
        assert_eq!((stats.disk_records, stats.disk_bytes), (4, total));
        assert_eq!(stats.inbound_rate, INITIAL_STAGED_DISK_RATE);
        assert_eq!(stats.outbound_rate, INITIAL_STAGED_DISK_RATE);
        assert_eq!(store.limit(), total);

        // After the older sibling leaves, only the child can restore this path.
        let key = full.key_at(300).unwrap();
        let (reserved, temporary, path) = store
            .reserve_capture(
                key,
                None,
                full.bucket_at(300).unwrap(),
                4,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert_eq!(reserved.tail_pages, 4);
        assert_eq!(reserved.key, key);
        assert_eq!(path, directory.join(record::file_name(&key)));
        assert_eq!(temporary, directory.join(record::temporary_name(&key)));
        let bytes = reserved.length_with_row();
        assert_eq!(bytes, 2 * 4096 + 4 * PAGE_RECORD + ROW_RECORD);
        let sibling_bytes = sibling.length_with_row();
        assert_eq!(sibling_bytes, 2 * 4096 + PAGE_RECORD + ROW_RECORD);
        assert_eq!(
            unlinked(&log),
            [
                directory.join(record::file_name(&sibling.key)),
                directory.join(record::file_name(&leaf.key))
            ]
        );
        assert_eq!(log.borrow().calls.len(), 2);
        assert_eq!(
            store.used(),
            total - sibling_bytes - leaf.row_segment + bytes
        );
        assert_eq!(store.take_evicted(), [sibling.key, leaf.key]);
        assert!(store.take_evicted().is_empty());
        assert_eq!(store.index().len(), 3);
        let node = store.index().node(&key).unwrap();
        assert!(node.pinned() && !node.ready && node.row);
        assert_eq!(node.location.bytes, bytes);
        assert!(store.index()[&child.key].row);
        assert_eq!(store.index().node(&root.key).unwrap().children(), 1);
    }

    #[test]
    fn a_stored_root_keeps_its_offered_ancestors_for_the_pool_put() {
        let (mut store, _log) = store_with(Vec::new(), 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        // No ancestor is indexed, so the record is a root that still names them all.
        let mut root = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(1),
        );
        root.ancestors.push(full.key_at(300).unwrap());
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        let stats = store.stats();
        assert_eq!(stats.root_records, [[0; crate::RootReason::COUNT]; 2]);
        assert_eq!(stats.root_pages, [[0; crate::RootReason::COUNT]; 2]);
        assert_eq!(stats.deeper_link_records, [0; 2]);
        assert_eq!(stats.deeper_link_pages, [0; 2]);
        assert_eq!(
            store.index().ancestor_keys(&root.key),
            [full.key_at(700).unwrap(), full.key_at(300).unwrap()]
        );
    }

    #[test]
    fn store_dedupes_shapes_records_and_applies_completions() {
        let (mut store, log) = store_with(Vec::new(), 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        match &log.borrow().calls[..] {
            [
                Call::Store {
                    id,
                    header,
                    temporary,
                    path,
                    pages,
                    slot,
                },
            ] => {
                assert_eq!(*id, JobId(1));
                assert_eq!(header.parent, None);
                assert_eq!(header.tail_pages, 10);
                assert_eq!(header.key, root.key);
                assert_eq!(header.bucket, root.bucket);
                assert_eq!(pages, &root.chain_pages);
                assert_eq!(*slot, StateSlotId(1));
                assert_eq!(*path, store.directory().join(record::file_name(&root.key)));
                assert_eq!(
                    *temporary,
                    store.directory().join(record::temporary_name(&root.key))
                );
            }
            other => panic!("unexpected calls {other:?}"),
        }
        let node = store.index().node(&root.key).unwrap();
        assert!(node.pinned() && !node.ready && node.row);
        let root_bytes = node.location.bytes;
        assert_eq!(root_bytes, 2 * 4096 + 10 * PAGE_RECORD + ROW_RECORD);
        assert_eq!(store.used(), root_bytes);

        // The same key again is skipped without a second call, and a record
        // being written never matches a lookup.
        assert_ne!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 1);
        assert_eq!(store.stats().outbound_in_flight, 1);
        assert_eq!(log.borrow().calls.len(), 1);
        assert!(store.lookup(&full, 0, u64::MAX).is_none());

        // A child of a record being written is shaped as its child.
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
        match &log.borrow().calls[1] {
            Call::Store {
                id, header, pages, ..
            } => {
                assert_eq!(*id, JobId(2));
                assert_eq!(header.parent, Some(root.key));
                assert_eq!(header.tail_pages, 10);
                assert_eq!(pages, &child.chain_pages[10..]);
            }
            other => panic!("unexpected call {other:?}"),
        }
        assert_eq!(store.index().node(&root.key).unwrap().children(), 1);

        // A checkpoint whose parent the store never saw becomes a root record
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
        assert_eq!(
            store.plan_record(&orphan),
            (None, orphan.chain_pages.clone())
        );
        assert_eq!(store.store(&orphan).unwrap(), StoreOutcome::Queued);
        match &log.borrow().calls[2] {
            Call::Store {
                id, header, pages, ..
            } => {
                assert_eq!(*id, JobId(3));
                assert_eq!(header.parent, None);
                assert_eq!(header.tail_pages, 31);
                assert_eq!(pages, &orphan.chain_pages);
            }
            other => panic!("unexpected call {other:?}"),
        }
        assert_eq!(store.stats().outbound_in_flight, 3);
        let orphan_bytes = store.record(&orphan.key).unwrap().bytes;

        // The root's completion makes it ready, unpinned, and matchable.
        let events = complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(1),
                result: Ok(root_bytes),
            },
            &mut store,
        );
        match &events[..] {
            [
                StoreEvent::Stored {
                    checkpoint,
                    key,
                    result,
                },
            ] => {
                assert_eq!(*checkpoint, root.id);
                assert_eq!(*key, root.key);
                assert_eq!(*result.as_ref().unwrap(), root_bytes);
            }
            other => panic!("unexpected events {other:?}"),
        }
        let node = store.index().node(&root.key).unwrap();
        assert!(!node.pinned() && node.ready);
        let stats = store.stats();
        assert_eq!(
            (stats.stored, stats.bytes_out, stats.outbound_in_flight),
            (1, root_bytes, 2)
        );
        assert!(stats.outbound_rate > 0.0 && stats.outbound_rate.is_finite());
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, root.key);
        assert_eq!(
            (hit.consumed_tokens, hit.resident_tokens, hit.pages),
            (700, 0, 10)
        );
        assert_eq!(hit.bytes, 10 * PAGE_RECORD + ROW_RECORD);
        assert_eq!(hit.tier, Tier::Nvme);
        assert_eq!(
            hit.estimated_seconds,
            hit.bytes as f64 / INITIAL_STAGED_DISK_RATE
        );
        assert_eq!(hit.chain.nodes, [root.key]);
        assert_eq!((store.stats().lookups, store.stats().hits), (2, 1));

        // The deeper root record wins once it completes.
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(3),
                result: Ok(orphan_bytes),
            },
            &mut store,
        );
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.consumed_tokens, 1990);
        assert_eq!(hit.chain.nodes, [orphan.key]);
        assert_eq!(hit.pages, 31);

        // A failed write leaves no record and returns its bytes.
        let child_bytes = store.record(&child.key).unwrap().bytes;
        let used = store.used();
        let events = complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(2),
                result: Err("disk full".into()),
            },
            &mut store,
        );
        match &events[..] {
            [
                StoreEvent::Stored {
                    checkpoint,
                    key,
                    result,
                },
            ] => {
                assert_eq!(*checkpoint, child.id);
                assert_eq!(*key, child.key);
                assert_eq!(result.as_ref().unwrap_err().to_string(), "disk full");
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(store.record(&child.key).is_none());
        assert_eq!(store.used(), used - child_bytes);
        assert_eq!(store.index().node(&root.key).unwrap().children(), 0);
        let stats = store.stats();
        assert_eq!(
            (
                stats.store_failed,
                stats.outbound_in_flight,
                stats.disk_records
            ),
            (1, 0, 2)
        );
        assert_eq!(stats.disk_bytes, root_bytes + orphan_bytes);
        assert!(store.take_evicted().is_empty());
        assert_eq!(log.borrow().calls.len(), 3);

        // Completions for unknown jobs are ignored.
        let events = complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(9),
                result: Ok(1),
            },
            &mut store,
        );
        assert!(events.is_empty());

        // The store refuses a checkpoint whose chain cannot hold its tail.
        let mut short = checkpoint(&mut ids, &full, 1000, None, pages(0..3), 15, StateSlotId(1));
        short.tail_pages = 15;
        assert!(store.store(&short).is_err());
        assert!(store.record(&short.key).is_none());

        store.close().unwrap();
        assert!(log.borrow().closed);
    }

    #[test]
    fn a_failed_parent_write_leaves_a_remnant_until_its_children_go() {
        let root_bytes = 2 * 4096 + 10 * PAGE_RECORD + ROW_RECORD;
        let (mut store, log) = store_with(Vec::new(), 2 * root_bytes);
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
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.used(), 2 * root_bytes);

        let events = complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(1),
                result: Err("torn".into()),
            },
            &mut store,
        );
        assert_eq!(events.len(), 1);
        let remnant = store.index().node(&root.key).unwrap();
        assert!(!remnant.ready && !remnant.row && !remnant.pinned());
        assert_eq!((remnant.children(), remnant.location.bytes), (1, 0));
        assert_eq!(store.used(), root_bytes);
        assert_eq!(store.stats().store_failed, 1);

        // The remnant is no parent for later records.
        store.index.pin(&root.key).unwrap();
        let grandchild = checkpoint(
            &mut ids,
            &full,
            1990,
            Some(700),
            pages(0..31),
            21,
            StateSlotId(3),
        );
        assert_eq!(
            store.plan_record(&grandchild),
            (None, grandchild.chain_pages.clone())
        );
        assert!(
            store
                .reserve_capture(
                    grandchild.key,
                    Some(root.key),
                    grandchild.bucket,
                    21,
                    true,
                    true,
                    crate::CaptureRole::Endpoint,
                )
                .is_err()
        );
        assert!(store.record(&grandchild.key).is_none());

        store.index.unpin(&root.key).unwrap();

        // The child becomes ready, but no chain passes through the remnant.
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(2),
                result: Ok(root_bytes),
            },
            &mut store,
        );
        assert!(store.index().node(&child.key).unwrap().ready);
        assert!(store.lookup(&full, 0, u64::MAX).is_none());

        // Evicting the child takes the remnant with it; only the child's file is unlinked.
        let key = full.key_at(704).unwrap();
        let (reserved, _, _) = store
            .reserve_capture(
                key,
                None,
                full.bucket_at(704).unwrap(),
                11,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            unlinked(&log),
            [store.directory().join(record::file_name(&child.key))]
        );
        assert_eq!(log.borrow().calls.len(), 3);
        assert_eq!(store.take_evicted(), [child.key]);
        assert!(store.index().node(&root.key).is_none());
        assert!(store.index().node(&child.key).is_none());
        assert_eq!(store.used(), reserved.length_with_row());
        assert_eq!(store.index().len(), 1);
    }

    #[test]
    fn a_transient_restore_failure_keeps_the_record_offered() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = header(&geometry, &full, 700, None);
        let leaf = header(&geometry, &full, 1990, Some(700));
        let records = vec![
            scanned(&directory, root, 0, true),
            scanned(&directory, leaf.clone(), 1, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, 2 * total);
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, leaf.key);
        let ticket = InboundTicket {
            key: hit.key,
            pages: (100..100 + hit.pages as u32).map(PageId).collect(),
            slot: StateSlotId(2),
        };
        store.fetch(hit, ticket).unwrap();
        let events = complete(
            &log,
            TransportEvent::Fetched {
                id: JobId(1),
                result: Err(invalid("copy cancelled")),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(_) }] if *key == leaf.key
        ));
        assert!(store.index().nodes().all(|node| !node.pinned()));
        assert_eq!(store.stats().fetch_failed, 1);
        assert_eq!(store.lookup(&full, 700, u64::MAX).unwrap().key, leaf.key);
    }

    #[test]
    fn a_record_read_failure_is_not_offered_again() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = header(&geometry, &full, 700, None);
        let leaf = header(&geometry, &full, 1990, Some(700));
        let records = vec![
            scanned(&directory, root.clone(), 0, true),
            scanned(&directory, leaf.clone(), 1, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, 2 * total);

        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, leaf.key);
        let ticket = InboundTicket {
            key: hit.key,
            pages: (100..100 + hit.pages as u32).map(PageId).collect(),
            slot: StateSlotId(2),
        };
        store.fetch(hit, ticket).unwrap();
        log.borrow_mut().events.push(TransportEvent::Fetched {
            id: JobId(1),
            result: Err(invalid("page checksum mismatch").with_record_read()),
            excluded_wait: Duration::ZERO,
        });
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { result: Err(_), .. }]
        ));

        // A record whose bytes could not be restored is not offered again, so
        // every later admission does not repeat the same failing transfer. Its
        // ancestor stays available, because only the failed endpoint's row was
        // dropped.
        assert_eq!(store.lookup(&full, 0, u64::MAX).unwrap().key, root.key);
        assert!(store.lookup(&full, 700, u64::MAX).is_none());
    }

    #[test]
    fn can_fetch_tracks_records_in_flight_limit() {
        let geometry = geometry();
        let directory = directory();
        let full = history(1000);
        let root = header(&geometry, &full, 700, None);
        let record = scanned(&directory, root.clone(), 0, true);
        let bytes = record.bytes;
        let (mut store, log) = store_with(vec![record], 2 * bytes);
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        let ticket = InboundTicket {
            key: hit.key,
            pages: (100..100 + hit.pages as u32).map(PageId).collect(),
            slot: StateSlotId(1),
        };

        for idx in 0..RECORDS_IN_FLIGHT {
            assert!(store.can_fetch(&hit), "slot {idx} should be available");
            store.fetch(hit.clone(), ticket.clone()).unwrap();
        }
        assert_eq!(store.stats().inbound_in_flight, RECORDS_IN_FLIGHT);
        assert!(!store.can_fetch(&hit));
        assert!(store.fetch(hit.clone(), ticket.clone()).is_err());

        let events = complete(
            &log,
            TransportEvent::Fetched {
                id: JobId(1),
                result: Ok(hit.bytes),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        assert_eq!(events.len(), 1);
        assert_eq!(store.stats().inbound_in_flight, RECORDS_IN_FLIGHT - 1);
        assert!(store.can_fetch(&hit));
        store.fetch(hit, ticket).unwrap();
        assert_eq!(store.stats().inbound_in_flight, RECORDS_IN_FLIGHT);
    }

    #[test]
    fn fetch_plans_segments_after_skipped_pages_and_pins_the_chain() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = header(&geometry, &full, 700, None);
        let child = endpoint_header(&geometry, &full, 1300, Some(700));
        let leaf = header(&geometry, &full, 1990, Some(1300));
        let records = vec![
            scanned(&directory, root.clone(), 0, true),
            scanned(&directory, child.clone(), 1, true),
            scanned(&directory, leaf.clone(), 2, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, 2 * total);

        let hit = store.lookup(&full, 1000, u64::MAX).unwrap();
        assert_eq!(hit.chain.nodes, [child.key, leaf.key]);
        assert_eq!(
            (hit.chain.skip_pages, hit.pages, hit.resident_tokens),
            (5, 16, 1000)
        );
        let bytes = 16 * PAGE_RECORD + ROW_RECORD;
        assert_eq!(hit.bytes, bytes);
        let ticket = |pages: u32| InboundTicket {
            key: hit.key,
            pages: (100..100 + pages).map(PageId).collect(),
            slot: StateSlotId(2),
        };

        // A ticket of the wrong size or key is refused before anything is pinned.
        assert!(store.fetch(hit.clone(), ticket(15)).is_err());
        let mut wrong = ticket(16);
        wrong.key = root.key;
        assert!(store.fetch(hit.clone(), wrong).is_err());
        assert!(store.index().nodes().all(|node| !node.pinned()));
        assert!(log.borrow().calls.is_empty());

        store.fetch(hit.clone(), ticket(16)).unwrap();
        match &log.borrow().calls[..] {
            [Call::Fetch { id, plan, ticket }] => {
                assert_eq!(*id, JobId(1));
                assert_eq!(ticket.pages.len(), 16);
                assert_eq!(
                    *plan,
                    [
                        FetchSegment {
                            path: directory.join(record::file_name(&child.key)),
                            header: child.clone(),
                            first_page: 5,
                            pages: 5,
                            row: false,
                        },
                        FetchSegment {
                            path: directory.join(record::file_name(&leaf.key)),
                            header: leaf.clone(),
                            first_page: 0,
                            pages: 11,
                            row: true,
                        }
                    ]
                );
            }
            other => panic!("unexpected calls {other:?}"),
        }
        let pins = |store: &DiskStore| {
            [&root.key, &child.key, &leaf.key].map(|key| store.index().node(key).unwrap().pins())
        };
        assert_eq!(pins(&store), [0, 1, 1]);
        assert_eq!(store.stats().inbound_in_flight, 1);

        // A second restore of the same chain is an independent job.
        let again = store.lookup(&full, 1000, u64::MAX).unwrap();
        store.fetch(again, ticket(16)).unwrap();
        assert_eq!(pins(&store), [0, 2, 2]);

        // Both reads pin their segments. Pressure must also preserve the unpinned root row.
        let key = full.key_at(300).unwrap();
        assert!(
            store
                .reserve_capture(
                    key,
                    None,
                    full.bucket_at(300).unwrap(),
                    4,
                    true,
                    true,
                    crate::CaptureRole::Endpoint
                )
                .unwrap()
                .is_some()
        );
        assert!(store.index().node(&root.key).unwrap().row);
        store.limit = store.used();
        assert!(
            store
                .reserve_capture(
                    full.key_at(400).unwrap(),
                    None,
                    full.bucket_at(400).unwrap(),
                    6,
                    true,
                    true,
                    crate::CaptureRole::Endpoint,
                )
                .unwrap()
                .is_none()
        );
        assert!(log.borrow().calls[2..].is_empty());
        assert!(store.index()[&root.key].row);
        assert_eq!(
            store.record(&root.key).unwrap().bytes,
            root.length_with_row()
        );
        assert_eq!(pins(&store), [0, 2, 2]);

        let events = complete(
            &log,
            TransportEvent::Fetched {
                id: JobId(1),
                result: Ok(bytes),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        match &events[..] {
            [StoreEvent::Fetched { key, result }] => {
                assert_eq!(*key, leaf.key);
                assert_eq!(*result.as_ref().unwrap(), bytes);
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert_eq!(pins(&store), [0, 1, 1]);
        let stats = store.stats();
        assert_eq!(
            (stats.fetched, stats.bytes_in, stats.reused_tokens),
            (1, bytes, 990)
        );
        assert_eq!(stats.inbound_in_flight, 1);
        assert!(stats.inbound_rate > 0.0 && stats.inbound_rate.is_finite());

        let events = complete(
            &log,
            TransportEvent::Fetched {
                id: JobId(2),
                result: Err("checksum".into()),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        match &events[..] {
            [StoreEvent::Fetched { key, result }] => {
                assert_eq!(*key, leaf.key);
                assert!(result.is_err());
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert_eq!(pins(&store), [0, 0, 0]);
        let stats = store.stats();
        assert_eq!(
            (stats.fetched, stats.fetch_failed, stats.inbound_in_flight),
            (1, 1, 0)
        );
        assert_eq!(stats.reused_tokens, 990);

        // Releasing both readers lets the interior row compact. A failed truncate
        // keeps its physical bytes charged, and the root still supplies its row.
        let used = store.used();
        assert!(
            matches!(log.borrow().calls.last(), Some(Call::Truncate { id: JobId(3), path, .. })
            if *path == directory.join(record::file_name(&child.key)))
        );
        assert!(!store.index()[&child.key].row);
        let events = complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(3),
                result: Err("busy".into()),
            },
            &mut store,
        );
        assert!(events.is_empty());
        assert_eq!(
            store.record(&child.key).unwrap().bytes,
            child.length_with_row()
        );
        assert!(store.index()[&root.key].row);
        assert_eq!(store.used(), used + ROW_RECORD);
        assert!(store.maintenance.is_empty());
    }

    #[test]
    fn reserving_a_child_never_evicts_its_parent_and_an_oversized_record_evicts_nothing() {
        let root_bytes = 2 * 4096 + 10 * PAGE_RECORD + ROW_RECORD;
        let (mut store, log) = store_with(Vec::new(), root_bytes + 4096);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(1),
                result: Ok(root_bytes),
            },
            &mut store,
        );

        // With only the parent to evict, the child is skipped and the parent stays.
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        assert_ne!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 1);
        assert!(unlinked(&log).is_empty());
        assert_eq!(log.borrow().calls.len(), 1);
        let node = store.index().node(&root.key).unwrap();
        assert!(node.ready && !node.pinned());
        assert_eq!(node.children(), 0);
        assert_eq!((store.used(), store.index().len()), (root_bytes, 1));
        assert!(store.take_evicted().is_empty());

        // Beside its parent the child fits, and the parent ends unpinned.
        store.limit = 2 * root_bytes;
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        let node = store.index().node(&root.key).unwrap();
        assert_eq!((node.children(), node.pins()), (1, 0));
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(2),
                result: Ok(root_bytes),
            },
            &mut store,
        );
        let mut branch = history(700);
        branch.append(&[5; 700], &[]).unwrap();
        let sibling = checkpoint(
            &mut ids,
            &branch,
            1400,
            Some(700),
            pages(0..21),
            11,
            StateSlotId(3),
        );
        let sibling_bytes = 2 * 4096 + 11 * PAGE_RECORD + ROW_RECORD;
        store.limit = 2 * root_bytes + sibling_bytes;
        assert_eq!(store.store(&sibling).unwrap(), StoreOutcome::Queued);
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(3),
                result: Ok(sibling_bytes),
            },
            &mut store,
        );
        assert_eq!(store.index().node(&root.key).unwrap().children(), 2);

        // A grandchild's parent is the least recently used leaf, so the
        // younger sibling is the one evicted.
        let grandchild = checkpoint(
            &mut ids,
            &full,
            1990,
            Some(1300),
            pages(0..31),
            11,
            StateSlotId(4),
        );
        assert_eq!(store.store(&grandchild).unwrap(), StoreOutcome::Queued);
        assert_eq!(
            unlinked(&log),
            [store.directory().join(record::file_name(&sibling.key))]
        );
        assert_eq!(store.take_evicted(), [sibling.key]);
        let parent = store.index().node(&child.key).unwrap();
        assert!(parent.ready && !parent.pinned());
        assert_eq!(parent.children(), 1);
        assert_eq!(store.index().node(&root.key).unwrap().children(), 1);
        assert_eq!(
            store.index().node(&grandchild.key).unwrap().parent,
            Some(child.key)
        );
        assert_eq!(store.used(), 2 * root_bytes + sibling_bytes);
        // The sibling's unlink took job 4; the grandchild's write is job 5.
        complete(
            &log,
            TransportEvent::Stored {
                header: None,
                id: JobId(5),
                result: Ok(sibling_bytes),
            },
            &mut store,
        );
        // Committing the grandchild submits a sixth call to truncate its
        // non-root parent's row; the root and the new leaf retain theirs.
        assert!(matches!(
            &log.borrow().calls[5],
            Call::Truncate { id: JobId(6), path, length }
                if *path == store.directory().join(record::file_name(&child.key))
                    && *length == root_bytes - ROW_RECORD
        ));
        assert!(store.index().node(&root.key).unwrap().row);
        assert!(!store.index().node(&child.key).unwrap().row);
        assert!(store.index().node(&grandchild.key).unwrap().row);
        assert_eq!(store.used(), 2 * root_bytes + sibling_bytes - ROW_RECORD);
        assert_eq!(store.pending_bytes(), sibling_bytes + ROW_RECORD);

        // A record larger than the whole limit is skipped before anything is evicted.
        store.limit = store.used();
        let long = history(4000);
        let huge = checkpoint(
            &mut ids,
            &long,
            3010,
            None,
            pages(0..47),
            47,
            StateSlotId(5),
        );
        assert!(2 * 4096 + 47 * PAGE_RECORD + ROW_RECORD > store.limit());
        assert_ne!(store.store(&huge).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 2);
        assert_eq!(log.borrow().calls.len(), 6);
        assert_eq!(store.index().len(), 3);
        assert_eq!(store.used(), store.limit());

        // Reservation refuses an indexed key and an unknown parent before
        // evicting anything.
        assert!(
            store
                .reserve_capture(
                    root.key,
                    None,
                    root.bucket,
                    10,
                    true,
                    true,
                    crate::CaptureRole::Endpoint
                )
                .is_err()
        );
        let unknown = full.key_at(1000).unwrap();
        assert!(
            store
                .reserve_capture(
                    full.key_at(1100).unwrap(),
                    Some(unknown),
                    full.bucket_at(1100).unwrap(),
                    1,
                    true,
                    true,
                    crate::CaptureRole::Endpoint,
                )
                .is_err()
        );
        assert_eq!(log.borrow().calls.len(), 6);
        assert_eq!(store.index().len(), 3);
        assert!(store.index().nodes().all(|node| !node.pinned()));
        complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(6),
                result: Ok(()),
            },
            &mut store,
        );
        assert_eq!(store.used(), store.limit());
        // Only the earlier sibling unlink remains charged as pending reclaim.
        assert_eq!(store.pending_bytes(), sibling_bytes);
    }

    #[test]
    fn reserving_under_a_page_only_parent_keeps_it_through_the_cascade() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = header(&geometry, &full, 700, None);
        let leaf = header(&geometry, &full, 1300, Some(700));
        let records = vec![
            scanned(&directory, root.clone(), 0, false),
            scanned(&directory, leaf.clone(), 1, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, total);

        // A second child of the page-only root needs the leaf's bytes. Removing
        // the leaf would cascade into the childless root, which is the parent
        // being named, so the root survives and the child is indexed under it.
        let mut branch = history(700);
        branch.append(&[5; 700], &[]).unwrap();
        let key = branch.key_at(1340).unwrap();
        let (reserved, _, _) = store
            .reserve_capture(
                key,
                Some(root.key),
                branch.bucket_at(1340).unwrap(),
                10,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert_eq!(reserved.length_with_row(), leaf.length_with_row());
        assert_eq!(
            unlinked(&log),
            [directory.join(record::file_name(&leaf.key))]
        );
        assert_eq!(store.take_evicted(), [leaf.key]);
        let parent = store.index().node(&root.key).unwrap();
        assert!(parent.ready && !parent.row && !parent.pinned());
        assert_eq!(parent.children(), 1);
        assert_eq!(store.index().node(&key).unwrap().parent, Some(root.key));
        assert_eq!(store.used(), root.row_segment + reserved.length_with_row());
        assert_eq!(store.index().len(), 2);

        // Once the child is ready, the chain through the page-only root matches.
        store
            .commit_record(key, Ok(reserved.length_with_row()), None)
            .unwrap();
        let hit = store.lookup(&branch, 0, u64::MAX).unwrap();
        assert_eq!(hit.chain.nodes, [root.key, key]);
        assert_eq!(hit.pages, 20);
    }

    #[test]
    fn failed_unlinks_and_truncates_keep_their_bytes_against_the_limit() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = endpoint_header(&geometry, &full, 64, None);
        let interior = endpoint_header(&geometry, &full, 700, Some(64));
        let child = endpoint_header(&geometry, &full, 1300, Some(700));
        let leaf = endpoint_header(&geometry, &full, 1990, Some(1300));
        let records = vec![
            scanned(&directory, root.clone(), 40, true),
            scanned(&directory, interior.clone(), 15, true),
            scanned(&directory, child.clone(), 10, true),
            scanned(&directory, leaf.clone(), 20, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, total);
        store.index_mut().pin(&leaf.key).unwrap();
        let key = full.key_at(300).unwrap();
        let bucket = full.bucket_at(300).unwrap();
        assert!(
            store
                .reserve_capture(
                    key,
                    None,
                    bucket,
                    4,
                    true,
                    true,
                    crate::CaptureRole::Endpoint
                )
                .unwrap()
                .is_none()
        );
        match &log.borrow().calls[..] {
            [
                Call::Truncate { id: first, .. },
                Call::Truncate { id: second, .. },
            ] => assert_eq!((*first, *second), (JobId(1), JobId(2))),
            other => panic!("unexpected calls {other:?}"),
        }
        assert_eq!(store.used(), total - 2 * ROW_RECORD);

        // Redundant child rows are reclaimed before eviction compacts the older interior row.
        // The older interior row's truncate fails: its file keeps the row bytes, so the
        // record regains its length and the budget its bytes; the child's
        // succeeds and changes nothing further.
        let events = complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(2),
                result: Err("busy".into()),
            },
            &mut store,
        );
        assert!(events.is_empty());
        assert_eq!(
            store.record(&interior.key).unwrap().bytes,
            interior.length_with_row()
        );
        assert!(!store.index().node(&interior.key).unwrap().row);
        assert_eq!(store.used(), total - ROW_RECORD);
        complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(1),
                result: Ok(()),
            },
            &mut store,
        );
        assert_eq!(store.record(&child.key).unwrap().bytes, child.row_segment);
        assert_eq!(store.stats().disk_bytes, total - ROW_RECORD);

        // Releasing the leaf lets the whole chain go. The child's unlink fails,
        // so its bytes stay charged although the record left the index.
        store.index_mut().unpin(&leaf.key).unwrap();
        let (reserved, _, _) = store
            .reserve_capture(
                key,
                None,
                bucket,
                4,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert_eq!(store.take_evicted(), [leaf.key, child.key, interior.key]);
        assert_eq!(
            store.used(),
            root.length_with_row() + reserved.length_with_row()
        );
        match &log.borrow().calls[2..] {
            [
                Call::Unlink { id: first, .. },
                Call::Unlink { id: second, .. },
                Call::Unlink { id: third, .. },
            ] => assert_eq!((*first, *second, *third), (JobId(3), JobId(4), JobId(5))),
            other => panic!("unexpected calls {other:?}"),
        }
        for (id, result) in [
            (JobId(3), Ok(())),
            (JobId(4), Err("permission denied".into())),
            (JobId(5), Ok(())),
            (JobId(9), Err("unknown".into())),
        ] {
            let events = complete(&log, TransportEvent::Unlinked { id, result }, &mut store);
            assert!(events.is_empty());
        }
        assert_eq!(
            store.used(),
            root.length_with_row() + reserved.length_with_row() + child.row_segment
        );
        let stats = store.stats();
        assert_eq!(
            (
                stats.disk_records,
                stats.disk_bytes,
                stats.disk_reserved_records,
                stats.disk_reserved_bytes,
            ),
            (
                1,
                root.length_with_row(),
                1,
                reserved.length_with_row(),
            )
        );
        assert!(store.maintenance.is_empty());
    }

    #[test]
    fn pinned_leaves_compact_ancestors_and_release_cascades_to_page_only_parents() {
        let geometry = geometry();
        let directory = directory();
        let full = history(2000);
        let root = endpoint_header(&geometry, &full, 64, None);
        let interior = endpoint_header(&geometry, &full, 700, Some(64));
        let child = endpoint_header(&geometry, &full, 1300, Some(700));
        let leaf = endpoint_header(&geometry, &full, 1990, Some(1300));
        let records = vec![
            scanned(&directory, root.clone(), 40, true),
            scanned(&directory, interior.clone(), 15, true),
            scanned(&directory, child.clone(), 10, true),
            scanned(&directory, leaf.clone(), 20, true),
        ];
        let total: u64 = records.iter().map(|record| record.bytes).sum();
        let (mut store, log) = store_with(records, total);
        store.index_mut().pin(&leaf.key).unwrap();

        // With the leaf pinned, reclaim the redundant child row before
        // eviction compacts the older interior row. The record still does not fit.
        let key = full.key_at(300).unwrap();
        let bucket = full.bucket_at(300).unwrap();
        assert!(
            store
                .reserve_capture(
                    key,
                    None,
                    bucket,
                    4,
                    true,
                    true,
                    crate::CaptureRole::Endpoint
                )
                .unwrap()
                .is_none()
        );
        match &log.borrow().calls[..] {
            [
                Call::Truncate {
                    path: first,
                    length: first_length,
                    ..
                },
                Call::Truncate {
                    path: second,
                    length: second_length,
                    ..
                },
            ] => {
                assert_eq!(*first, directory.join(record::file_name(&child.key)));
                assert_eq!(*first_length, child.row_segment);
                assert_eq!(*second, directory.join(record::file_name(&interior.key)));
                assert_eq!(*second_length, interior.row_segment);
            }
            other => panic!("unexpected calls {other:?}"),
        }
        assert_eq!(store.used(), total - 2 * ROW_RECORD);
        assert!(!store.index().node(&interior.key).unwrap().row);
        assert!(!store.index().node(&child.key).unwrap().row);
        assert_eq!(store.record(&child.key).unwrap().bytes, child.row_segment);
        assert!(store.take_evicted().is_empty());
        assert!(store.index().node(&key).is_none());

        // Page-only ancestors still supply pages to the leaf's chain but no
        // longer match on their own.
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(
            hit.chain.nodes,
            [root.key, interior.key, child.key, leaf.key]
        );
        assert_eq!(hit.pages, 31);
        assert_eq!(
            store.lookup(&history(1300), 0, u64::MAX).unwrap().key,
            root.key
        );

        // Releasing the pin lets the leaf go, and its page-only ancestors follow.
        store.index_mut().unpin(&leaf.key).unwrap();
        let (reserved, _, _) = store
            .reserve_capture(
                key,
                None,
                bucket,
                4,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            unlinked(&log),
            [&leaf, &child, &interior].map(|header| directory.join(record::file_name(&header.key)))
        );
        assert_eq!(store.take_evicted(), [leaf.key, child.key, interior.key]);
        assert_eq!(
            store.used(),
            root.length_with_row() + reserved.length_with_row()
        );
        assert_eq!(store.index().len(), 2);
        assert!(store.index()[&root.key].row);
        assert!(store.index().node(&key).unwrap().pinned());

        // Committing the reserved record directly, as the composite does.
        store
            .commit_record(key, Ok(reserved.length_with_row()), None)
            .unwrap();
        let node = store.index().node(&key).unwrap();
        assert!(node.ready && !node.pinned());
        assert_eq!(store.stats().stored, 1);
        assert!(store.commit_record(interior.key, Ok(0), None).is_err());
    }

    #[test]
    fn windows_split_segments_at_the_window_size_and_carry_the_row_last() {
        let plans = plan_windows([(5u32, 3usize, false), (0, 0, false), (2, 130, true)], false);
        let summary: Vec<_> = plans
            .iter()
            .map(|plan| {
                (
                    plan.segment,
                    plan.index,
                    plan.first,
                    plan.count,
                    plan.offset,
                    plan.row,
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (0, 0, 5, 3, 0, false),
                (2, 1, 2, 64, 3, false),
                (2, 2, 66, 64, 67, false),
                (2, 3, 130, 2, 131, true),
            ]
        );
        let row_only = plan_windows([(0, 0, true)], false);
        assert_eq!(row_only.len(), 1);
        assert_eq!((row_only[0].count, row_only[0].row), (0, true));
        let exact = plan_windows([(0, 64, true)], false);
        assert_eq!(exact.len(), 1);
        assert_eq!((exact[0].count, exact[0].row), (64, true));
        assert!(plan_windows([], false).is_empty());
        assert!(plan_windows([(0, 0, false)], false).is_empty());
    }

    fn stopped_transfers() -> SharedCopier {
        StoppedCopier::shared(&geometry()).unwrap()
    }

    /// Caller-owned aligned buffers: the slots of an unregistered pool.
    fn host_pool() -> SlabPool {
        let layout = Layout::new(&geometry()).unwrap();
        SlabPool::new(
            layout.page_record_bytes,
            crate::offload::intake_slots(&layout, 1),
            crate::offload::intake_slots(&layout, 1),
        )
        .unwrap()
    }

    fn page_slabs(pool: &mut SlabPool, count: usize, seed: u64) -> Vec<Slot> {
        (0..count as u64)
            .map(|index| {
                let slot = pool.allocate_page().unwrap();
                pattern(pool.page_mut(slot), seed + index);
                slot
            })
            .collect()
    }

    fn row_slab(pool: &mut SlabPool, seed: u64) -> Slot {
        let slot = pool.allocate_page().unwrap();
        pattern(pool.page_mut(slot), seed);
        slot
    }

    fn addresses(pool: &SlabPool, slots: &[Slot]) -> Vec<usize> {
        slots.iter().map(|slot| pool.slot_address(*slot)).collect()
    }

    fn transport_events(staged: &mut Staged, count: usize) -> Vec<TransportEvent> {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut events = Vec::new();
        while events.len() < count {
            assert!(
                Instant::now() < deadline,
                "{} of {count} transport events within 60 s",
                events.len()
            );
            staged.poll(&mut events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(events.len(), count);
        events
    }

    /// Nothing in flight, no disk job owned, no shared segment or window held,
    /// and no disk reply awaited.
    pub(super) fn settled(staged: &Staged) -> bool {
        staged.in_flight() == (0, 0)
            && staged.owners.is_empty()
            && staged.resources.disk_outstanding == 0
            && staged.maintenance.is_empty()
            && staged.device.settled()
    }

    pub(super) fn corrupt(path: &Path, offset: u64) {
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        let mut byte = [0u8; 1];
        file.read_exact(&mut byte).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&[byte[0] ^ 0x5a]).unwrap();
    }

    #[test]
    fn staged_reads_reject_changed_headers_before_writing_host_or_staging_slabs() {
        let Some(directory) = test_directory("disk-store", "changed-header") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let expected = header(&geometry, &history(200), 200, None);
        let mut variants = Vec::new();
        let mut changed = expected.clone();
        changed.key.digest[0] ^= 1;
        variants.push(("key", changed));
        let mut changed = expected.clone();
        changed.ranks[0].planes[0] -= 1;
        variants.push(("geometry", changed));
        let mut changed = expected.clone();
        changed.ranks[0].planes[0] += 4096;
        changed.row_segment += u64::from(changed.tail_pages) * 4096;
        variants.push(("page-size", changed));
        let mut changed = expected.clone();
        changed.ranks[0].row_bytes += 4096;
        variants.push(("row-size", changed));
        for (name, changed) in variants {
            let path = directory.join(format!("{name}.ckpt"));
            let mut bytes = vec![0x5a; changed.length_with_row() as usize];
            bytes[..record::HEADER_BYTES].copy_from_slice(&changed.encode().unwrap());
            fs::write(&path, bytes).unwrap();
            for device in [false, true] {
                let mut pool = SlabPool::new(
                    PAGE_RECORD,
                    layout.record_slots(4, true) + layout.row_slots(),
                    0,
                )
                .unwrap();
                for index in 0..4 {
                    pool.page_mut(Slot(index)).fill(0xee);
                }
                for index in 0..2 {
                    pool.page_mut(Slot(index)).fill(0xee);
                }
                let page = pool.slot_address(Slot(0));
                let row = pool.slot_address(Slot(0));
                let (host, staging) = if device {
                    (None, Some(pool))
                } else {
                    (Some(pool), None)
                };
                let mut staged = Staged::new(
                    staging,
                    stopped_transfers(),
                    DiskThread::start("flare-offload-disk").unwrap(),
                );
                if device {
                    staged
                        .fetch(
                            JobId(1),
                            vec![FetchSegment {
                                path: path.clone(),
                                header: expected.clone(),
                                first_page: 0,
                                pages: 1,
                                row: true,
                            }],
                            &InboundTicket {
                                key: expected.key,
                                pages: pages(0..1),
                                slot: StateSlotId(0),
                            },
                        )
                        .unwrap();
                } else {
                    staged
                        .read_into(
                            JobId(1),
                            path.clone(),
                            expected.clone(),
                            0,
                            vec![page],
                            Some(vec![row]),
                        )
                        .unwrap();
                }
                match &transport_events(&mut staged, 1)[..] {
                    [
                        TransportEvent::Fetched {
                            result: Err(error), ..
                        },
                    ] => assert!(
                        error.to_string().contains("different header"),
                        "{name}, device={device}: {error}"
                    ),
                    other => panic!("{name}, device={device}: {other:?}"),
                }
                assert!(settled(&staged));
                let pool = host.as_ref().or_else(|| staged.pool()).unwrap();
                for index in 0..4 {
                    assert!(
                        pool.page(Slot(index)).iter().all(|byte| *byte == 0xee),
                        "{name} changed page {index}, device={device}"
                    );
                }
                for index in 0..2 {
                    assert!(
                        pool.page(Slot(index)).iter().all(|byte| *byte == 0xee),
                        "{name} changed row {index}, device={device}"
                    );
                }
                staged.close().unwrap();
            }
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn compacted_record_is_atomically_rewritten_and_survives_rescan() {
        let Some(directory) = test_directory("disk-store", "row-replacement") else {
            return;
        };
        let full = history(500);
        let root = header(&geometry(), &full, 128, None);
        let child = header(&geometry(), &full, 256, Some(128));
        let mut pool = host_pool();
        let source = page_slabs(&mut pool, 2, 17);
        let row = row_slab(&mut pool, 19);
        let mut staged = Staged::new(
            None,
            stopped_transfers(),
            DiskThread::start("row-refill").unwrap(),
        );
        for (id, header) in [(1, &root), (2, &child)] {
            staged
                .write_from(
                    JobId(id),
                    header.clone(),
                    directory.join(record::temporary_name(&header.key)),
                    directory.join(record::file_name(&header.key)),
                    addresses(&pool, &source),
                    Some(vec![pool.slot_address(row)]),
                    None,
                )
                .unwrap();
            assert!(matches!(
                &transport_events(&mut staged, 1)[0],
                TransportEvent::Stored { result: Ok(_), .. }
            ));
        }
        staged
            .truncate(
                JobId(3),
                directory.join(record::file_name(&root.key)),
                root.row_segment,
            )
            .unwrap();
        assert!(matches!(
            &transport_events(&mut staged, 1)[0],
            TransportEvent::Truncated { result: Ok(_), .. }
        ));
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned = record::scan(&guard, &IDENTITY, &FINGERPRINT, geometry()[0].page_tokens, &record::rank_sizes(&geometry())).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry(),
            scanned,
            Box::new(staged),
        )
        .unwrap();
        let (replacement, temporary, path) = store
            .reserve_capture(
                root.key,
                None,
                root.bucket,
                2,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        assert!(!store.index.complete(&child.key));
        for slot in &source {
            pool.page_mut(*slot).fill(0x87);
        }
        pool.page_mut(row).fill(0x91);
        store
            .transport
            .staged_mut()
            .unwrap()
            .write_from(
                JobId(4),
                replacement.clone(),
                temporary,
                path.clone(),
                addresses(&pool, &source),
                Some(vec![pool.slot_address(row)]),
                None,
            )
            .unwrap();
        assert!(matches!(
            &transport_events(store.transport.staged_mut().unwrap(), 1)[0],
            TransportEvent::Stored { result: Ok(_), .. }
        ));
        store
            .commit_record(root.key, Ok(replacement.length_with_row()), None)
            .unwrap();
        assert!(store.index.complete(&child.key));
        let bytes = fs::read(&path).unwrap();
        let layout = Layout::new(&geometry()).unwrap();
        for page in 0..2 {
            for plane in 0..2 {
                let offset = (replacement.page_segment
                    + page * layout.page_record_bytes
                    + layout.ranks[0].plane_offsets[plane]) as usize;
                assert!(
                    bytes[offset..offset + 8192]
                        .iter()
                        .all(|byte| *byte == 0x87)
                );
            }
        }
        assert!(
            bytes[replacement.row_segment as usize..]
                .iter()
                .all(|byte| *byte == 0x91)
        );
        store.close().unwrap();
        drop(store);
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned = record::scan(&guard, &IDENTITY, &FINGERPRINT, geometry()[0].page_tokens, &record::rank_sizes(&geometry())).unwrap();
        assert_eq!(scanned.len(), 2);
        assert!(scanned.iter().all(|record| record.row));
        drop(guard);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn staged_moves_records_between_files_and_caller_buffers_without_a_pool() {
        let Some(directory) = test_directory("disk-store", "host-buffers") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        const PAGES: usize = WINDOW_PAGES + 6;
        let mut pool = SlabPool::new(PAGE_RECORD, 2 * layout.record_slots(PAGES, true), 0).unwrap();
        let mut staged = Staged::new(
            None,
            stopped_transfers(),
            DiskThread::start("flare-offload-disk").unwrap(),
        );
        let full = history(5000);
        let consumed = PAGES as u64 * PAGE_TOKENS + 3;
        let header = header(&geometry, &full, consumed, None);
        assert_eq!(header.tail_pages as usize, PAGES);
        let sources = page_slabs(&mut pool, PAGES, 1);
        let source_row = row_slab(&mut pool, 99);
        let source_addresses = addresses(&pool, &sources);
        let path = directory.join(record::file_name(&header.key));
        let temporary = directory.join(record::temporary_name(&header.key));

        // Without a pool, device pipelines are refused; host pipelines check
        // their arguments before taking the job.
        let mut ids = Ids::new();
        let checkpoint = checkpoint(
            &mut ids,
            &full,
            consumed,
            None,
            pages(0..PAGES as u32),
            PAGES,
            StateSlotId(1),
        );
        assert!(
            staged
                .store(
                    JobId(1),
                    header.clone(),
                    temporary.clone(),
                    path.clone(),
                    &checkpoint,
                    false,
                )
                .is_err()
        );
        let segment = FetchSegment {
            path: path.clone(),
            header: header.clone(),
            first_page: 0,
            pages: PAGES as u32,
            row: true,
        };
        let ticket = InboundTicket {
            key: header.key,
            pages: pages(0..PAGES as u32),
            slot: StateSlotId(1),
        };
        assert!(staged.fetch(JobId(1), vec![segment], &ticket).is_err());
        assert!(
            staged
                .write_from(
                    JobId(1),
                    header.clone(),
                    temporary.clone(),
                    path.clone(),
                    source_addresses[..PAGES - 1].to_vec(),
                    Some(vec![pool.slot_address(source_row)]),
                    None,
                )
                .is_err()
        );
        assert!(
            staged
                .read_into(JobId(1), path.clone(), header.clone(), 0, Vec::new(), None)
                .is_err()
        );
        assert!(settled(&staged));

        // Two windows and the row stream into the file; a second job under
        // the same id is refused while the first is in flight.
        staged
            .write_from(
                JobId(1),
                header.clone(),
                temporary.clone(),
                path.clone(),
                source_addresses.clone(),
                Some(vec![pool.slot_address(source_row)]),
                None,
            )
            .unwrap();
        assert!(
            staged
                .write_from(
                    JobId(1),
                    header.clone(),
                    temporary.clone(),
                    path.clone(),
                    source_addresses.clone(),
                    Some(vec![pool.slot_address(source_row)]),
                    None,
                )
                .is_err()
        );
        assert_eq!(staged.in_flight(), (1, 0));
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Stored { id, result, .. }] => {
                assert_eq!(*id, JobId(1));
                assert_eq!(*result.as_ref().unwrap(), header.length_with_row());
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert_eq!(fs::metadata(&path).unwrap().len(), header.length_with_row());
        assert!(!temporary.exists());
        let scanned = record::scan(
            &crate::testing::directory_lock(&directory).unwrap(),
            &IDENTITY,
            &FINGERPRINT,
            geometry[0].page_tokens,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].header.key, header.key);
        assert!(scanned[0].row);
        assert!(settled(&staged));

        // A suffix of the pages and the row land in caller buffers byte-exact,
        // and pages can be read without the row.
        let targets = page_slabs(&mut pool, PAGES, 1000);
        let target_row = row_slab(&mut pool, 1999);
        const SKIP: usize = 5;
        staged
            .read_into(
                JobId(2),
                path.clone(),
                header.clone(),
                SKIP as u32,
                addresses(&pool, &targets[..PAGES - SKIP]),
                Some(vec![pool.slot_address(target_row)]),
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(2));
                assert_eq!(
                    *result.as_ref().unwrap(),
                    layout.record_bytes((PAGES - SKIP) as u64)
                );
            }
            other => panic!("unexpected events {other:?}"),
        }
        for (target, source) in targets.iter().zip(&sources[SKIP..]) {
            assert!(pool.page(*target) == pool.page(*source));
        }
        assert_eq!(
            &pool.page(target_row)[..ROW_RECORD as usize],
            &pool.page(source_row)[..ROW_RECORD as usize]
        );
        staged
            .read_into(
                JobId(3),
                path.clone(),
                header.clone(),
                PAGES as u32 - 2,
                addresses(&pool, &targets[PAGES - 2..]),
                None,
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(3));
                assert_eq!(*result.as_ref().unwrap(), 2 * layout.page_record_bytes);
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(pool.page(targets[PAGES - 2]) == pool.page(sources[PAGES - 2]));
        assert!(pool.page(targets[PAGES - 1]) == pool.page(sources[PAGES - 1]));
        assert!(settled(&staged));

        // A missing file fails at open and a corrupted page fails its
        // checksum; both leave nothing in flight.
        staged
            .read_into(
                JobId(4),
                directory.join("missing.ckpt"),
                header.clone(),
                0,
                addresses(&pool, &targets[..1]),
                None,
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(4));
                assert!(result.as_ref().unwrap_err().is_record_read());
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(settled(&staged));
        corrupt(
            &path,
            header.page_segment + 10 * layout.page_record_bytes + 100,
        );
        staged
            .read_into(
                JobId(5),
                path.clone(),
                header.clone(),
                0,
                addresses(&pool, &targets),
                Some(vec![pool.slot_address(target_row)]),
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(5));
                assert!(result.as_ref().unwrap_err().is_record_read());
                assert!(
                    result
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("checksum")
                );
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(settled(&staged));

        // Truncation drops the row, after which reading it fails; unlinking
        // removes the file, and unlinking again fails.
        staged
            .truncate(JobId(6), path.clone(), header.row_segment)
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Truncated { id, result }] => {
                assert_eq!(*id, JobId(6));
                result.as_ref().unwrap();
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert_eq!(fs::metadata(&path).unwrap().len(), header.row_segment);
        staged
            .read_into(
                JobId(7),
                path.clone(),
                header.clone(),
                WINDOW_PAGES as u32,
                addresses(&pool, &targets[..PAGES - WINDOW_PAGES]),
                Some(vec![pool.slot_address(target_row)]),
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(7));
                assert!(result.is_err());
            }
            other => panic!("unexpected events {other:?}"),
        }
        staged.unlink(JobId(8), path.clone()).unwrap();
        staged.unlink(JobId(9), path.clone()).unwrap();
        match &transport_events(&mut staged, 2)[..] {
            [
                TransportEvent::Unlinked {
                    id: first,
                    result: Ok(()),
                },
                TransportEvent::Unlinked {
                    id: second,
                    result: Ok(()),
                },
            ] => assert_eq!((*first, *second), (JobId(8), JobId(9))),
            other => panic!("unexpected events {other:?}"),
        }
        assert!(!path.exists());
        assert!(settled(&staged));

        staged.close().unwrap();
        assert!(
            staged
                .write_from(
                    JobId(10),
                    header.clone(),
                    temporary.clone(),
                    path.clone(),
                    source_addresses.clone(),
                    Some(vec![pool.slot_address(source_row)]),
                    None,
                )
                .is_err()
        );
        assert!(staged.truncate(JobId(10), path.clone(), 0).is_err());
        assert!(staged.unlink(JobId(10), path.clone()).is_err());
        let mut events = Vec::new();
        staged.poll(&mut events).unwrap();
        assert!(events.is_empty());
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn staged_failures_release_staging_slabs_and_abort_temporary_files() {
        let Some(directory) = test_directory("disk-store", "failures") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let mut host = host_pool();
        let mut staged = Staged::new(
            Some(
                SlabPool::new(
                    layout.page_record_bytes,
                    crate::offload::intake_slots(&layout, 1),
                    crate::offload::intake_slots(&layout, 1),
                )
                .unwrap(),
            ),
            stopped_transfers(),
            DiskThread::start("flare-offload-disk").unwrap(),
        );
        let full = history(2000);
        let mut ids = Ids::new();
        let free = |staged: &Staged| {
            let pool = staged.pool().unwrap();
            pool.free_slots()
        };
        let count = crate::offload::intake_slots(&layout, 1);
        let all = count;
        assert_eq!(free(&staged), all);

        // A record written from caller buffers gives the fetches below a file.
        let stored = header(&geometry, &full, 3 * PAGE_TOKENS + 1, None);
        let sources = page_slabs(&mut host, 3, 1);
        let source_row = row_slab(&mut host, 9);
        let source_addresses = addresses(&host, &sources);
        let path = directory.join(record::file_name(&stored.key));
        staged
            .write_from(
                JobId(1),
                stored.clone(),
                directory.join(record::temporary_name(&stored.key)),
                path.clone(),
                source_addresses.clone(),
                Some(vec![host.slot_address(source_row)]),
                None,
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Stored { id, result, .. }] => {
                assert_eq!(*id, JobId(1));
                result.as_ref().unwrap();
            }
            other => panic!("unexpected events {other:?}"),
        }

        // Without transfer threads a store fails at its first window: the
        // slots return to the pool at once, the temporary file is aborted once
        // its create reply arrives, and the failure is reported once.
        let device = header(&geometry, &full, 3 * PAGE_TOKENS + 2, None);
        let checkpoint = checkpoint(
            &mut ids,
            &full,
            3 * PAGE_TOKENS + 2,
            None,
            pages(0..3),
            3,
            StateSlotId(1),
        );
        let device_temporary = directory.join(record::temporary_name(&device.key));
        let device_path = directory.join(record::file_name(&device.key));
        staged
            .store(
                JobId(2),
                device.clone(),
                device_temporary.clone(),
                device_path.clone(),
                &checkpoint,
                false,
            )
            .unwrap();
        assert_eq!(staged.in_flight(), (1, 0));
        assert_eq!(free(&staged), all);
        assert!(staged.outbound[&JobId(2)].file == TemporaryFile::Creating);
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Stored { id, result, .. }] => {
                assert_eq!(*id, JobId(2));
                assert!(
                    result
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("no offload threads")
                );
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(!device_temporary.exists() && !device_path.exists());
        assert!(settled(&staged));
        assert_eq!(free(&staged), all);

        // A fetch reads its window from the file into staging and fails at
        // the upload: the slots are released after the read replies and the
        // file is closed.
        let ticket = InboundTicket {
            key: stored.key,
            pages: pages(10..13),
            slot: StateSlotId(2),
        };
        let segment = FetchSegment {
            path: path.clone(),
            header: stored.clone(),
            first_page: 0,
            pages: 3,
            row: true,
        };
        staged
            .fetch(JobId(3), vec![segment.clone()], &ticket)
            .unwrap();
        assert_eq!(free(&staged), count - 4);
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(3));
                assert!(!result.as_ref().unwrap_err().is_record_read());
                assert!(
                    result
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("no offload threads")
                );
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(settled(&staged));
        assert_eq!(free(&staged), all);

        // A file holding a different record than the index expects fails the
        // fetch at open.
        let mut other = segment.clone();
        other.header = device.clone();
        staged.fetch(JobId(4), vec![other], &ticket).unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { id, result, .. }] => {
                assert_eq!(*id, JobId(4));
                assert!(
                    result
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("different header")
                );
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(settled(&staged));
        assert_eq!(free(&staged), all);

        // A plan must take the row from its last record and cover the ticket.
        let mut no_row = segment.clone();
        no_row.row = false;
        assert!(staged.fetch(JobId(5), vec![no_row], &ticket).is_err());
        let short = InboundTicket {
            pages: pages(10..12),
            ..ticket.clone()
        };
        assert!(
            staged
                .fetch(JobId(5), vec![segment.clone()], &short)
                .is_err()
        );
        assert!(settled(&staged));

        // A commit that cannot rename into place removes the temporary file;
        // a create that cannot open its temporary file fails without an abort.
        let lost = header(&geometry, &full, 3 * PAGE_TOKENS + 4, None);
        let lost_temporary = directory.join(record::temporary_name(&lost.key));
        let missing = directory.join("missing");
        staged
            .write_from(
                JobId(6),
                lost.clone(),
                lost_temporary.clone(),
                missing.join(record::file_name(&lost.key)),
                source_addresses.clone(),
                Some(vec![host.slot_address(source_row)]),
                None,
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Fetched { .. }] => panic!("unexpected fetch event"),
            [TransportEvent::Stored { id, result, .. }] => {
                assert_eq!(*id, JobId(6));
                assert!(result.as_ref().unwrap_err().to_string().contains("rename"));
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(!lost_temporary.exists());
        staged
            .write_from(
                JobId(7),
                lost.clone(),
                missing.join(record::temporary_name(&lost.key)),
                directory.join(record::file_name(&lost.key)),
                source_addresses.clone(),
                Some(vec![host.slot_address(source_row)]),
                None,
            )
            .unwrap();
        match &transport_events(&mut staged, 1)[..] {
            [TransportEvent::Stored { id, result, .. }] => {
                assert_eq!(*id, JobId(7));
                assert!(result.is_err());
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(settled(&staged));
        assert_eq!(free(&staged), all);
        assert_eq!(
            record::scan(
                &crate::testing::directory_lock(&directory).unwrap(),
                &IDENTITY,
                &FINGERPRINT,
                geometry[0].page_tokens,
                &record::rank_sizes(&geometry)
            )
            .unwrap()
            .len(),
            1
        );
        staged.close().unwrap();
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn staged_close_waits_for_remaining_disk_jobs_even_with_queued_events() {
        let dir = std::env::temp_dir().join(format!(
            "flare-staged-close-queued-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let geometry = geometry();
        let transfers = StoppedCopier::shared(&geometry).unwrap();
        let (gate, ready, release) = crate::disk::IoGate::new();
        let disk = DiskThread::start_with_faults(
            "staged-close-queued",
            crate::disk::Faults {
                io_gate: Some(gate),
                ..Default::default()
            },
        )
        .unwrap();
        let mut staged = Staged::new(None, transfers, disk);
        // First job (Unlink) finishes immediately without hitting IoGate, queuing an event.
        staged.unlink(JobId(1), dir.join("missing.ckpt")).unwrap();
        let wait_first = Instant::now();
        while staged.events.is_empty() {
            assert!(wait_first.elapsed() < Duration::from_secs(5));
            staged.step();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!staged.events.is_empty());
        // Second job (Truncate) blocks on IoGate while `self.events` is non-empty.
        let target = dir.join("second.ckpt");
        fs::write(&target, b"0123456789").unwrap();
        staged.truncate(JobId(2), target.clone(), 4).unwrap();
        staged.step();
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            release.send(()).unwrap();
        });
        // `wait_disk_reply_inner(..., false)` must actually block rather than spinning on queued events.
        let before = Instant::now();
        assert!(staged.wait_disk_reply_inner(Duration::from_secs(5), false));
        assert!(before.elapsed() >= Duration::from_millis(10));
        assert!(before.elapsed() < Duration::from_secs(2));
        releaser.join().unwrap();
        staged.close().unwrap();
        assert_eq!(fs::metadata(&target).unwrap().len(), 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_holds_submissions_at_the_disk_queue_depth_and_finishes_every_record() {
        let Some(directory) = test_directory("disk-store", "queue-depth") else {
            return;
        };
        let geometry = geometry();
        let mut host = host_pool();
        let mut staged = Staged::new(
            None,
            stopped_transfers(),
            DiskThread::start("flare-offload-disk").unwrap(),
        );
        // Three windows, two staged at a time: a record first submits its
        // create and two page writes, then the third window with the row,
        // then the commit.
        const PAGES: usize = 2 * WINDOW_PAGES + 1;
        const RECORDS: u64 = 24;
        let sources = page_slabs(&mut host, PAGES, 1);
        let source_row = row_slab(&mut host, 7);
        let source_addresses = addresses(&host, &sources);
        let full = history(PAGES as u64 * PAGE_TOKENS + 100);
        let headers: Vec<Header> = (0..RECORDS)
            .map(|offset| header(&geometry, &full, PAGES as u64 * PAGE_TOKENS + offset, None))
            .collect();
        for (index, header) in headers.iter().enumerate() {
            staged
                .write_from(
                    JobId(index as u64 + 1),
                    header.clone(),
                    directory.join(record::temporary_name(&header.key)),
                    directory.join(record::file_name(&header.key)),
                    source_addresses.clone(),
                    Some(vec![host.slot_address(source_row)]),
                    None,
                )
                .unwrap();
        }
        // Twenty-one records submit their create and both page writes, the
        // next record's create fills the queue and its page writes hold, and
        // the last two hold before their create.
        assert_eq!(staged.resources.disk_outstanding, disk::QUEUE_DEPTH);
        let (held, partial) = staged
            .outbound
            .values()
            .fold((0, 0), |(held, partial), record| {
                if record.file == TemporaryFile::Unsubmitted {
                    (held + 1, partial)
                } else if record.active.iter().any(|window| !window.pages_submitted) {
                    (held, partial + 1)
                } else {
                    (held, partial)
                }
            });
        assert_eq!((held, partial), (2, 1));
        assert_eq!(staged.in_flight(), (RECORDS as usize, 0));

        let deadline = Instant::now() + Duration::from_secs(120);
        let mut events = Vec::new();
        while events.len() < RECORDS as usize {
            assert!(
                Instant::now() < deadline,
                "{} of {RECORDS} records within 120 s",
                events.len()
            );
            staged.poll(&mut events).unwrap();
            assert!(staged.resources.disk_outstanding <= disk::QUEUE_DEPTH);
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut done: Vec<u64> = events
            .iter()
            .map(|event| match event {
                TransportEvent::Stored { id, result, .. } => {
                    result.as_ref().unwrap();
                    id.0
                }
                other => panic!("unexpected event {other:?}"),
            })
            .collect();
        done.sort_unstable();
        assert_eq!(done, (1..=RECORDS).collect::<Vec<_>>());
        for header in &headers {
            assert_eq!(
                fs::metadata(directory.join(record::file_name(&header.key)))
                    .unwrap()
                    .len(),
                header.length_with_row()
            );
        }
        assert!(settled(&staged));
        assert_eq!(
            record::scan(
                &crate::testing::directory_lock(&directory).unwrap(),
                &IDENTITY,
                &FINGERPRINT,
                geometry[0].page_tokens,
                &record::rank_sizes(&geometry)
            )
            .unwrap()
            .len(),
            RECORDS as usize
        );
        staged.close().unwrap();
        fs::remove_dir_all(&directory).unwrap();
    }

    /// Write the record file of `header` with known pages, their checksums and a
    /// row; returns the pages and the row.
    pub(super) fn write_record(directory: &Path, header: &mut Header, seed: u8) -> (Vec<Vec<u8>>, Vec<u8>) {
        let tail = header.tail_pages as usize;
        let pages: Vec<Vec<u8>> = (0..tail)
            .map(|p| {
                (0..PAGE_RECORD as usize)
                    .map(|i| (i * 3 + p + seed as usize) as u8)
                    .collect()
            })
            .collect();
        let row: Vec<u8> = (0..ROW_RECORD as usize)
            .map(|i| (i + seed as usize) as u8)
            .collect();
        header.row_checksum = record::checksum(&row);
        let mut file = vec![0u8; header.length_with_row() as usize];
        file[..record::HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
        for (index, page) in pages.iter().enumerate() {
            let at = header.page_segment as usize + index * PAGE_RECORD as usize;
            file[at..at + page.len()].copy_from_slice(page);
            let sum = header.checksum_segment() as usize + index * 8;
            file[sum..sum + 8].copy_from_slice(&record::checksum(page).to_le_bytes());
        }
        let at = header.row_segment as usize;
        file[at..at + row.len()].copy_from_slice(&row);
        fs::write(directory.join(record::file_name(&header.key)), file).unwrap();
        (pages, row)
    }

    #[test]
    fn records_on_disk_are_announced_and_exported_with_the_checksums_their_files_persist() {
        use crate::pool::{Announcer, HostWindow, Notice, Tier as PoolTier};
        let geometry = geometry();
        let directory = directory();
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let full = history(2000);
        let mut root = header(&geometry, &full, 700, None);
        let mut leaf = header(&geometry, &full, 1300, Some(700));
        let (root_pages, _) = write_record(&directory, &mut root, 1);
        let (leaf_pages, leaf_row) = write_record(&directory, &mut leaf, 2);
        let records = vec![
            scanned(&directory, root.clone(), 0, true),
            scanned(&directory, leaf.clone(), 1, true),
        ];
        let (mut store, _log) = store_with(records, 1 << 30);
        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        store.flush_announcements();
        let notices = announcer.take_batch(10).unwrap();
        assert_eq!(notices.len(), 2, "both files are announced");
        assert!(
            notices
                .iter()
                .all(|n| matches!(n, Notice::Saved(e) if e.tier == PoolTier::Nvme))
        );
        assert_eq!(
            store.pin_export(PoolTier::Dram, leaf.key, 0, true).err(),
            Some(ExportRefusal::NotFound)
        );
        let mut pin = store.pin_export(PoolTier::Nvme, leaf.key, 0, true).unwrap();
        let chain = pin.chain().clone();
        assert_eq!(chain.records.len(), 2);
        assert_eq!(chain.total_pages, 20);
        assert_eq!(chain.records[0].key, root.key);
        assert!(store.index.nodes().all(|node| node.pinned()));
        // Pages and checksums come from the files.
        let window = HostWindow {
            record: 0,
            first_page: 2,
            page_count: 3,
            row: false,
        };
        let mut dst = vec![0u8; 3 * PAGE_RECORD as usize];
        let sums = pin.read(&window, &mut dst).unwrap();
        assert_eq!(dst[..PAGE_RECORD as usize], root_pages[2][..]);
        assert_eq!(sums.pages[0], record::checksum(&root_pages[2]));
        let window = HostWindow {
            record: 1,
            first_page: 9,
            page_count: 1,
            row: true,
        };
        let mut dst = vec![0u8; (PAGE_RECORD + ROW_RECORD) as usize];
        let sums = pin.read(&window, &mut dst).unwrap();
        assert_eq!(dst[PAGE_RECORD as usize..], leaf_row[..]);
        assert_eq!(sums.row, Some(record::checksum(&leaf_row)));
        // A page that rotted on disk is served as it is, with the checksum it
        // was written with, so the requester's check fails.
        let path = directory.join(record::file_name(&leaf.key));
        let mut file = fs::read(&path).unwrap();
        file[leaf.page_segment as usize + 5] ^= 1;
        fs::write(&path, file).unwrap();
        let window = HostWindow {
            record: 1,
            first_page: 0,
            page_count: 1,
            row: false,
        };
        let mut dst = vec![0u8; PAGE_RECORD as usize];
        let sums = pin.read(&window, &mut dst).unwrap();
        assert_ne!(record::checksum(&dst), sums.pages[0]);
        assert_eq!(sums.pages[0], record::checksum(&leaf_pages[0]));
        // Starting inside the leaf needs only the leaf.
        let suffix = store
            .pin_export(PoolTier::Nvme, leaf.key, 700 + 640, false)
            .unwrap();
        assert_eq!(suffix.chain().records.len(), 1);
        drop(suffix);
        // Dropping the pins releases the records at the next flush.
        drop(pin);
        store.flush_announcements();
        assert!(store.index.nodes().all(|node| !node.pinned()));
        // Nothing further changed, so nothing further is announced.
        store.flush_announcements();
        assert!(announcer.take_batch(10).is_none());
    }

    fn announced(store: &mut DiskStore) -> crate::pool::Announcer {
        let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        store.flush_announcements();
        announcer
    }

    #[test]
    fn a_spilling_store_holds_the_coldest_leaf_until_its_move_ends() {
        let full = history(1000);
        let cold = header(&geometry(), &full, 128, None);
        let warm = header(&geometry(), &full, 256, None);
        let limit = cold.length_with_row() + warm.length_with_row();
        let records = vec![
            scanned(&directory(), cold.clone(), 0, true),
            scanned(&directory(), warm.clone(), 1, true),
        ];
        let (mut store, log) = store_with(records, limit);
        let _announcer = announced(&mut store);
        store.set_spill(true);

        // Room for one more page: the coldest file is held, nothing is unlinked.
        assert!(!store.make_room(PAGE_RECORD).unwrap());
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(
            (retiring[0].key, retiring[0].tier, retiring[0].row),
            (cold.key, PoolTier::Nvme, true)
        );
        assert!(unlinked(&log).is_empty());
        assert!(store.index.node(&cold.key).unwrap().pinned());

        // The held file already covers the request: nothing more is chosen.
        assert!(!store.make_room(PAGE_RECORD).unwrap());
        assert!(store.take_retiring().is_empty());

        // A failed move keeps the file, which is offered again.
        crate::store::TierStore::retired(
            &mut store,
            cold.key,
            PoolTier::Nvme,
            Retirement::Failed,
            &[],
        );
        assert!(unlinked(&log).is_empty());
        assert!(!store.index.node(&cold.key).unwrap().pinned());
        assert!(!store.make_room(PAGE_RECORD).unwrap());
        assert_eq!(store.take_retiring()[0].key, cold.key);

        // Once moved, the file is unlinked and its bytes are free.
        crate::store::TierStore::retired(
            &mut store,
            cold.key,
            PoolTier::Nvme,
            Retirement::Moved,
            &[],
        );
        assert_eq!(unlinked(&log).len(), 1);
        assert!(!store.index.contains(&cold.key));
        assert_eq!(store.take_evicted(), [cold.key]);
        assert!(store.make_room(PAGE_RECORD).unwrap());
    }

    #[test]
    fn a_busy_or_unavailable_manager_leaves_local_lru_as_the_end() {
        let full = history(1000);
        let cold = header(&geometry(), &full, 128, None);
        let warm = header(&geometry(), &full, 256, None);
        let limit = cold.length_with_row() + warm.length_with_row();
        let (mut store, log) = store_with(
            vec![
                scanned(&directory(), cold.clone(), 0, true),
                scanned(&directory(), warm.clone(), 1, true),
            ],
            limit,
        );
        let _announcer = announced(&mut store);
        store.set_spill(true);
        store.maintain();
        let selected = store.take_retiring();
        assert!(!selected.is_empty());
        for r in selected {
            store.retired(&r.key, Retirement::Failed).unwrap();
        }
        store.set_spill(false);
        assert!(store.index.contains(&cold.key));
        assert!(unlinked(&log).is_empty());
        assert!(store.make_room(PAGE_RECORD).unwrap());
        assert!(!store.index.contains(&cold.key));
        assert!(store.index.contains(&warm.key));
        assert_eq!(unlinked(&log).len(), 1);
        assert_eq!(store.stats().dropped[3], 1);
        assert!(store.stats().held[1] > 0);
    }

    #[test]
    fn a_store_that_is_not_spilling_unlinks_the_coldest_leaf_as_before() {
        let full = history(1000);
        let cold = header(&geometry(), &full, 128, None);
        let warm = header(&geometry(), &full, 256, None);
        let limit = cold.length_with_row() + warm.length_with_row();
        let records = vec![
            scanned(&directory(), cold.clone(), 0, true),
            scanned(&directory(), warm.clone(), 1, true),
        ];
        let (mut store, log) = store_with(records, limit);
        let _announcer = announced(&mut store);
        // Spilling was on and the manager went away.
        store.set_spill(true);
        store.set_spill(false);
        assert!(store.make_room(PAGE_RECORD).unwrap());
        assert!(store.take_retiring().is_empty());
        assert_eq!(unlinked(&log).len(), 1);
        assert!(!store.index.contains(&cold.key));
    }

    #[test]
    fn a_moved_record_stays_until_the_pin_that_reads_it_is_released() {
        use crate::pool::Tier as PoolTier;
        let geometry = geometry();
        let directory = directory();
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let full = history(2000);
        let mut leaf = header(&geometry, &full, 700, None);
        write_record(&directory, &mut leaf, 1);
        let (mut store, log) = store_with(
            vec![scanned(&directory, leaf.clone(), 0, true)],
            leaf.length_with_row(),
        );
        let _announcer = announced(&mut store);
        store.set_spill(true);
        assert!(!store.make_room(PAGE_RECORD).unwrap());
        assert_eq!(store.take_retiring().remove(0).key, leaf.key);
        let pin = store.pin_export(PoolTier::Nvme, leaf.key, 0, true).unwrap();

        crate::store::TierStore::retired(
            &mut store,
            leaf.key,
            PoolTier::Nvme,
            Retirement::Moved,
            &[],
        );
        assert!(unlinked(&log).is_empty(), "a pin still reads the file");
        drop(pin);
        store.flush_announcements();
        assert_eq!(unlinked(&log).len(), 1);
        assert!(!store.index.contains(&leaf.key));
    }

    #[test]
    fn a_publication_starts_the_disk_copy() {
        let (mut store, log) = store_with(Vec::new(), 1 << 30);
        let full = history(1000);
        let mut ids = Ids::new();
        let publication = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
        assert_eq!(store.store(&publication).unwrap(), StoreOutcome::Queued);
        assert_eq!(log.borrow().calls.len(), 1);
    }
    #[test]
    fn adaptive_records_spill_recover_restore_and_reject_corrupt_shares() {
        use crate::{composite::CompositeStore, memory::MemoryStore, testing::SimulatedGpu};
        const PAGES: usize = WINDOW_PAGES + 3;
        for composite in [false, true] {
            for pooled in [false, true] {
                for mode in 0..3 {
                    for same_row in [false, true] {
                        let Some(directory) = test_directory(
                            "replicated",
                            &format!("{composite}-{pooled}-{mode}-{same_row}"),
                        ) else {
                            return;
                        };
                        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 12288); 4];
                        let layout = Layout::new(&geometry).unwrap();
                        let intake = crate::offload::intake_slots(&layout, 1);
                        let pool = SlabPool::new(
                            layout.page_record_bytes,
                            layout.record_slots(PAGES, true) + intake + 16,
                            intake,
                        )
                        .unwrap();
                        let (copies, device) = SimulatedGpu::shared_mapped(&geometry).unwrap();
                        let (memory_copies, memory_device) =
                            SimulatedGpu::shared_mapped(&geometry).unwrap();
                        let page_data: Vec<Vec<u8>> = (0..PAGES)
                            .map(|page| {
                                let mut bytes = vec![0; layout.page_record_bytes as usize];
                                for (rank, part) in layout.ranks.iter().enumerate() {
                                    pattern(
                                        &mut bytes[part.page_offset as usize
                                            ..part.page_offset as usize + 4096],
                                        (page
                                            + if mode == 0 || (mode == 2 && page % 2 == 0) {
                                                0
                                            } else {
                                                rank
                                            }) as u64,
                                    );
                                }
                                bytes
                            })
                            .collect();
                        let mut row_data = vec![0; layout.row_record_bytes as usize];
                        for (rank, part) in layout.ranks.iter().enumerate() {
                            pattern(
                                &mut row_data
                                    [part.row_offset as usize..part.row_offset as usize + 12288],
                                if same_row { 100 } else { 100 + rank as u64 },
                            );
                        }
                        for gpu in [&device, &memory_device] {
                            for (page, bytes) in page_data.iter().enumerate() {
                                gpu.pages.lock().unwrap().insert(page as u32, bytes.clone());
                            }
                            gpu.rows.lock().unwrap().insert(1, row_data.clone());
                        }
                        let disk = DiskStore::new(
                            record::DirectoryLock::acquire(&directory).unwrap(),
                            IDENTITY,
                            FINGERPRINT,
                            1 << 30,
                            geometry.clone(),
                            Vec::new(),
                            Box::new(Staged::new(
                                Some(pool.clone()),
                                copies,
                                DiskThread::start("replicated-write").unwrap(),
                            )),
                        )
                        .unwrap();
                        let mut store: Box<dyn TierStore> = if composite {
                            let memory =
                                MemoryStore::new_flat(IDENTITY, pool.clone(), memory_copies)
                                    .unwrap();
                            let mut store = CompositeStore::new(memory, disk).unwrap();
                            store.drain_on_shutdown = Duration::from_secs(5);
                            Box::new(store)
                        } else {
                            Box::new(disk)
                        };
                        if pooled {
                            store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
                        }
                        let full = history(PAGES as u64 * PAGE_TOKENS + 3);
                        let checkpoint = checkpoint(
                            &mut Ids::new(),
                            &full,
                            full.token_count(),
                            None,
                            pages(0..PAGES as u32),
                            PAGES,
                            StateSlotId(1),
                        );
                        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
                        poll_until(&mut *store, Instant::now() + Duration::from_secs(15), |e| {
                            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
                        });
                        store.close().unwrap();
                        let packed = !pooled && (mode == 0 || same_row);
                        assert_eq!(
                            store.stats().packed_records,
                            [u64::from(composite && packed), u64::from(packed)]
                        );
                        assert_eq!(
                            store.stats().per_rank_records,
                            [u64::from(composite && !packed), u64::from(!packed)]
                        );
                        assert_eq!(store.stats().abandoned_stores, 0);
                        drop(store);
                        let pool = SlabPool::new(
                            layout.page_record_bytes,
                            layout.record_slots(PAGES, true) + intake + 16,
                            intake,
                        )
                        .unwrap();
                        let guard = record::DirectoryLock::acquire(&directory).unwrap();
                        let mut scanned = record::scan(
                            &guard,
                            &IDENTITY,
                            &FINGERPRINT,
                            PAGE_TOKENS,
                            &record::rank_sizes(&geometry),
                        )
                        .unwrap();
                        assert_eq!(scanned.len(), 1);
                        let saved = scanned.remove(0);
                        let header = saved.header.clone();
                        if pooled || (mode != 0 && !same_row) {
                            assert!(!header.replicated());
                            assert_eq!(saved.bytes, header.length_with_row());
                        } else {
                            assert_eq!(header.replication().pages, mode == 0);
                            assert_eq!(header.replication().row, same_row);
                            assert_eq!(saved.bytes, header.length_with_row());
                            let full_bytes = header.page_segment
                                + PAGES as u64 * layout.page_record_bytes
                                + layout.row_record_bytes;
                            assert!(saved.bytes < full_bytes);
                        }
                        assert!(saved.row);
                        assert_eq!(header.fingerprint, FINGERPRINT);
                        let (copies, restored) = SimulatedGpu::shared_mapped(&geometry).unwrap();
                        let mut recovered = DiskStore::new(
                            guard,
                            IDENTITY,
                            FINGERPRINT,
                            1 << 30,
                            geometry.clone(),
                            vec![saved.clone()],
                            Box::new(Staged::new(
                                Some(pool.clone()),
                                copies,
                                DiskThread::start("replicated-read").unwrap(),
                            )),
                        )
                        .unwrap();
                        assert_eq!(recovered.used(), saved.bytes);
                        // Replicated local files are kept local when a pool is enabled later.
                        recovered
                            .announce_records(Announcer::new(Arc::new(tokio::sync::Notify::new())));
                        assert_eq!(
                            recovered.announced_entry(&checkpoint.key).is_some(),
                            !header.replicated()
                        );
                        let hit = recovered.lookup(&full, 2 * PAGE_TOKENS, u64::MAX).unwrap();
                        recovered
                            .fetch(
                                hit,
                                InboundTicket {
                                    key: checkpoint.key,
                                    pages: pages(1000..1000 + PAGES as u32 - 2),
                                    slot: StateSlotId(7),
                                },
                            )
                            .unwrap();
                        poll_until(
                            &mut recovered,
                            Instant::now() + Duration::from_secs(15),
                            |e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }),
                        );
                        for (index, bytes) in page_data.iter().skip(2).enumerate() {
                            assert_eq!(
                                &restored.pages.lock().unwrap()[&(1000 + index as u32)],
                                bytes
                            );
                        }
                        assert_eq!(restored.rows.lock().unwrap()[&7], row_data);
                        if !composite && !pooled && mode < 2 && !same_row {
                            let slots = pool.allocate(layout.record_slots(1, true)).unwrap();
                            for (number, offset) in [header.page_segment, header.row_segment]
                                .into_iter()
                                .enumerate()
                            {
                                let mut file = fs::OpenOptions::new()
                                    .read(true)
                                    .write(true)
                                    .open(&saved.path)
                                    .unwrap();
                                file.seek(SeekFrom::Start(offset)).unwrap();
                                let mut byte = [0];
                                file.read_exact(&mut byte).unwrap();
                                file.seek(SeekFrom::Start(offset)).unwrap();
                                file.write_all(&[byte[0] ^ 1]).unwrap();
                                let staged = recovered.transport.staged_mut().unwrap();
                                staged
                                    .read_into(
                                        JobId(100 + number as u64),
                                        saved.path.clone(),
                                        header.clone(),
                                        0,
                                        vec![pool.slot_address(slots[0])],
                                        Some(pool.addresses(&slots[1..])),
                                    )
                                    .unwrap();
                                let result = transport_events(staged, 1);
                                assert!(
                                    matches!(&result[..], [TransportEvent::Fetched { result: Err(error), .. }] if error.to_string().contains("checksum verification")),
                                    "{result:?}"
                                );
                                file.seek(SeekFrom::Start(offset)).unwrap();
                                file.write_all(&byte).unwrap();
                            }
                            pool.release(slots);
                        }
                        if composite && !pooled {
                            let (copier, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
                            let memory =
                                MemoryStore::new_flat(IDENTITY, pool.clone(), copier).unwrap();
                            let mut promoted = CompositeStore::new(memory, recovered).unwrap();
                            let hit = promoted.lookup(&full, 0, u64::MAX).unwrap();
                            promoted
                                .fetch(
                                    hit,
                                    InboundTicket {
                                        key: checkpoint.key,
                                        pages: pages(3000..3000 + PAGES as u32),
                                        slot: StateSlotId(9),
                                    },
                                )
                                .unwrap();
                            poll_until(
                                &mut promoted,
                                Instant::now() + Duration::from_secs(15),
                                |e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }),
                            );
                            for (i, bytes) in page_data.iter().enumerate() {
                                assert_eq!(&gpu.pages.lock().unwrap()[&(3000 + i as u32)], bytes);
                            }
                            assert_eq!(gpu.rows.lock().unwrap()[&9], row_data);
                            assert_eq!(
                                promoted.stats().packed_records[0],
                                u64::from(mode == 0 || same_row)
                            );
                            promoted.close().unwrap();
                            drop(promoted);
                        } else {
                            recovered.close().unwrap();
                            drop(recovered);
                        }
                        fs::remove_dir_all(directory).unwrap();
                    }
                }
            }
        }
    }
    /// Release the last GPU window first, one reply per poll, so writes arrive out of order.
    struct ReverseWindows {
        copier: SharedCopier,
        layout: Layout,
        replies: Vec<copier::Reply>,
        completed: Arc<Mutex<Vec<u32>>>,
    }
    impl PageCopier for ReverseWindows {
        fn layout(&self) -> &Layout {
            &self.layout
        }
        fn submit(&mut self, job: copier::Job) -> Result<()> {
            lock(&self.copier).submit(job)
        }
        fn poll(&mut self, replies: &mut Vec<copier::Reply>) {
            lock(&self.copier).poll(&mut self.replies);
            if let Some(reply) = self.replies.pop() {
                self.completed.lock().unwrap().push(reply.window);
                replies.push(reply);
            }
        }
        fn in_flight(&self) -> usize {
            lock(&self.copier).in_flight() + self.replies.len()
        }
        fn close(&mut self) -> Result<()> {
            lock(&self.copier).close()
        }
    }

    #[test]
    fn disk_only_windows_complete_out_of_order_and_abandon_a_later_mismatch() {
        for mismatch in [false, true] {
            let Some(directory) = test_directory("replicated", &format!("reverse-{mismatch}"))
            else {
                return;
            };
            let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 12288); 4];
            let layout = Layout::new(&geometry).unwrap();
            let intake = crate::offload::intake_slots(&layout, 1);
            let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
            let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
            let order = Arc::new(Mutex::new(Vec::new()));
            let copier = Arc::new(Mutex::new(ReverseWindows {
                copier,
                layout: layout.clone(),
                replies: Vec::new(),
                completed: order.clone(),
            }));
            let mut store = DiskStore::new(
                record::DirectoryLock::acquire(&directory).unwrap(),
                IDENTITY,
                FINGERPRINT,
                1 << 30,
                geometry,
                Vec::new(),
                Box::new(Staged::new(
                    Some(pool.clone()),
                    copier,
                    DiskThread::start("reverse-windows").unwrap(),
                )),
            )
            .unwrap();
            for page in 0..WINDOW_PAGES + 3 {
                let mut bytes = vec![7; layout.page_record_bytes as usize];
                // Window 1 decides packed first. A difference in window 0 must abandon this store.
                if mismatch && page == 0 {
                    bytes[4096] = 8;
                }
                gpu.pages.lock().unwrap().insert(page as u32, bytes);
            }
            gpu.rows
                .lock()
                .unwrap()
                .insert(1, vec![9; layout.row_record_bytes as usize]);
            let h = history((WINDOW_PAGES + 3) as u64 * PAGE_TOKENS + 3);
            let checkpoint = checkpoint(
                &mut Ids::new(),
                &h,
                h.token_count(),
                None,
                pages(0..(WINDOW_PAGES + 3) as u32),
                WINDOW_PAGES + 3,
                StateSlotId(1),
            );
            assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
            let events = poll_until(&mut store, Instant::now() + Duration::from_secs(10), |e| {
                matches!(e, StoreEvent::Stored { .. })
            });
            assert!(matches!(order.lock().unwrap().as_slice(), [1, 0]));
            assert_eq!(store.stats().abandoned_stores, u64::from(mismatch));
            assert_eq!(store.stats().store_failed, u64::from(mismatch));
            assert_eq!(store.stats().packed_records, [0, u64::from(!mismatch)]);
            assert_eq!(store.stats().per_rank_records, [0, 0]);
            if mismatch {
                assert!(
                    matches!(&events[..], [StoreEvent::Stored { result: Err(error), .. }] if error.carried().is_some_and(|e| e.is::<disk::ReplicaMismatch>()))
                );
                assert_eq!(store.used(), 0);
                assert!(store.record(&checkpoint.key).is_none());
                assert!(!directory.join(record::file_name(&checkpoint.key)).exists());
                assert!(
                    !directory
                        .join(record::temporary_name(&checkpoint.key))
                        .exists()
                );
            } else {
                assert!(matches!(
                    &events[..],
                    [StoreEvent::Stored { result: Ok(_), .. }]
                ));
                assert!(
                    store
                        .record(&checkpoint.key)
                        .unwrap()
                        .header
                        .replication()
                        .pages
                );
                let hit = store.lookup(&h, 0, u64::MAX).unwrap();
                store
                    .fetch(
                        hit,
                        InboundTicket {
                            key: checkpoint.key,
                            pages: pages(1000..1000 + (WINDOW_PAGES + 3) as u32),
                            slot: StateSlotId(9),
                        },
                    )
                    .unwrap();
                let deadline = Instant::now() + Duration::from_secs(10);
                poll_until(&mut store, deadline, |e| {
                    matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
                });
                assert_eq!(
                    gpu.pages.lock().unwrap()[&1000],
                    vec![7; layout.page_record_bytes as usize]
                );
                assert_eq!(
                    gpu.rows.lock().unwrap()[&9],
                    vec![9; layout.row_record_bytes as usize]
                );
            }
            assert_eq!(pool.free_slots(), pool.slot_count());
            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn compact_record_row_thins_recovers_and_refills() {
        let Some(directory) = test_directory("replicated", "thin-recover-refill") else {
            return;
        };
        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 12288); 4];
        let layout = Layout::new(&geometry).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, intake, intake).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = DiskStore::new(
            record::DirectoryLock::acquire(&directory).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool.clone()),
                copier,
                DiskThread::start("thin-compact").unwrap(),
            )),
        )
        .unwrap();
        let h = history(3 * PAGE_TOKENS + 3);
        let mut ids = Ids::new();
        let mut checkpoints = Vec::new();
        for i in 0..3 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(i, vec![i as u8 + 7; layout.page_record_bytes as usize]);
            gpu.rows
                .lock()
                .unwrap()
                .insert(i, vec![i as u8 + 19; layout.row_record_bytes as usize]);
            let parent = checkpoints
                .last()
                .map(|c: &PublishedCheckpoint| c.key.consumed_tokens);
            let c = checkpoint(
                &mut ids,
                &h,
                (i as u64 + 1) * PAGE_TOKENS + 3,
                parent,
                pages(0..i + 1),
                1,
                StateSlotId(i),
            );
            assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
            assert!(matches!(
                &poll_until(
                    &mut store,
                    Instant::now() + Duration::from_secs(10),
                    |e| matches!(e, StoreEvent::Stored { .. })
                )[..],
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
            checkpoints.push(c);
        }
        store.set_limit(store.used());
        let middle = &checkpoints[1];
        let deadline = Instant::now() + Duration::from_secs(10);
        while fs::metadata(&store.record(&middle.key).unwrap().path)
            .unwrap()
            .len()
            != store.record(&middle.key).unwrap().header.row_segment
        {
            assert!(Instant::now() < deadline);
            store.poll(&mut Vec::new()).unwrap();
        }
        assert_eq!(store.stats().rows_thinned, [0, 1]);
        assert_eq!(store.stats().packed_records, [0, 3]);
        store.close().unwrap();
        drop(store);
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned = record::scan(
            &guard,
            &IDENTITY,
            &FINGERPRINT,
            PAGE_TOKENS,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        assert_eq!(scanned.len(), 3);
        assert!(scanned.iter().all(|r| r.header.replicated()));
        assert!(
            !scanned
                .iter()
                .find(|r| r.header.key == middle.key)
                .unwrap()
                .row
        );
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            scanned,
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("refill-compact").unwrap(),
            )),
        )
        .unwrap();
        assert_eq!(
            store
                .lookup(&h, 0, middle.key.consumed_tokens + 1)
                .unwrap()
                .key,
            checkpoints[0].key
        );
        gpu.pages
            .lock()
            .unwrap()
            .insert(1, vec![8; layout.page_record_bytes as usize]);
        gpu.rows
            .lock()
            .unwrap()
            .insert(1, vec![20; layout.row_record_bytes as usize]);
        assert_eq!(store.store(middle).unwrap(), StoreOutcome::Queued);
        assert!(matches!(
            &poll_until(
                &mut store,
                Instant::now() + Duration::from_secs(10),
                |e| matches!(e, StoreEvent::Stored { .. })
            )[..],
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        let record = store.record(&middle.key).unwrap();
        assert!(
            record
                .header
                .row_present(fs::metadata(&record.path).unwrap().len())
        );
        assert_eq!(store.stats().row_refills, 1);
        assert_eq!(store.stats().packed_records, [0, 1]);
        let hit = store
            .lookup(&h, PAGE_TOKENS, middle.key.consumed_tokens + 1)
            .unwrap();
        assert_eq!(hit.key, middle.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: middle.key,
                    pages: pages(100..101),
                    slot: StateSlotId(9),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        assert_eq!(
            gpu.pages.lock().unwrap()[&100],
            vec![8; layout.page_record_bytes as usize]
        );
        assert_eq!(
            gpu.rows.lock().unwrap()[&9],
            vec![20; layout.row_record_bytes as usize]
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn packed_disk_round_trip_restart_mixed_profiles_and_compaction() {
        use crate::shared::codec::Plan;
        let Some(directory) = test_directory("disk", "packed-roundtrip") else {
            return;
        };

        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let gpu = crate::testing::GpuMemory::default();
        let profile_a = [0xAA; 32];
        let profile_b = [0xBB; 32];
        let open_store = |profile: [u8; 32], receive: Vec<[u8; 32]>| -> DiskStore {
            let guard = crate::testing::directory_lock(&directory).unwrap();
            let scanned = record::scan(
                &guard,
                &IDENTITY,
                &FINGERPRINT,
                PAGE_TOKENS,
                &record::rank_sizes(&geometry),
            )
            .unwrap();
            let pool = SlabPool::new(layout.page_record_bytes, 16, 0).unwrap();
            let copier = crate::testing::CodecCopier::new(
                layout.clone(),
                profile,
                Arc::new(Plan::new(layout.page_record_bytes as usize, &[]).unwrap()),
                Arc::new(Plan::new(layout.row_record_bytes as usize, &[]).unwrap()),
                gpu.clone(),
            )
            .with_receive(receive)
            .shared();
            DiskStore::new(
                guard,
                IDENTITY,
                FINGERPRINT,
                1 << 30,
                geometry.clone(),
                scanned,
                Box::new(Staged::new(
                    Some(pool),
                    copier,
                    DiskThread::start("packed-disk-test").unwrap(),
                )),
            )
            .unwrap()
        };

        let mut ids = Ids::new();
        let h = history(10 * PAGE_TOKENS + 5);
        let expected_pages: Vec<Vec<u8>> = (0..10u32)
            .map(|p| {
                (0..layout.page_record_bytes as usize)
                    .map(|j| ((j / 32 + p as usize) % 5) as u8)
                    .collect()
            })
            .collect();
        let expected_rows: Vec<Vec<u8>> = (0..3u32)
            .map(|r| {
                (0..layout.row_record_bytes as usize)
                    .map(|j| ((j / 16 + r as usize) % 4) as u8)
                    .collect()
            })
            .collect();
        for (i, p) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(i as u32, p.clone());
        }
        for (i, r) in expected_rows.iter().enumerate() {
            gpu.rows.lock().unwrap().insert(i as u32, r.clone());
        }
        let c1 = checkpoint(&mut ids, &h, 6 * PAGE_TOKENS + 1, None, pages(0..6), 6, StateSlotId(0));
        let c2 = checkpoint(
            &mut ids,
            &h,
            8 * PAGE_TOKENS + 2,
            Some(c1.key.consumed_tokens),
            pages(0..8),
            2,
            StateSlotId(1),
        );
        let c3 = checkpoint(
            &mut ids,
            &h,
            10 * PAGE_TOKENS + 3,
            Some(c2.key.consumed_tokens),
            pages(0..10),
            2,
            StateSlotId(2),
        );

        let deadline = || Instant::now() + Duration::from_secs(10);

        // Phase 1: Write c1 + c2 with profile A as v4 packed files.
        let mut store = open_store(profile_a, vec![profile_a, profile_b]);
        for c in [&c1, &c2] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            assert!(matches!(
                &poll_until(&mut store, deadline(), |e| matches!(e, StoreEvent::Stored { .. }))[..],
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
        }
        let r1 = store.record(&c1.key).unwrap();
        assert!(r1.header.packed.is_some());
        let raw_len = header(&geometry, &h, c1.key.consumed_tokens, None).length(true);
        assert!(
            r1.bytes < raw_len / 2,
            "expected compressed v4 file well below raw length ({} vs {raw_len})",
            r1.bytes
        );
        assert_eq!(fs::metadata(&r1.path).unwrap().len(), r1.bytes);
        store.close().unwrap();
        drop(store);

        // Step 2: Restart with write profile B + receive [A, B], restore c2, write c3 with B,
        // compact c2 (row truncation), and verify mixed-profile + compacted chain across restart.
        let mut store = open_store(profile_b, vec![profile_a, profile_b]);
        assert_eq!(store.index().len(), 2);
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: pages(100..108),
                    slot: StateSlotId(10),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline(), |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        for i in 0..8usize {
            assert_eq!(gpu.pages.lock().unwrap()[&(100 + i as u32)], expected_pages[i]);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&10], expected_rows[1]);

        assert_eq!(store.store(&c3).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, deadline(), |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        assert!(store.record(&c3.key).unwrap().header.packed.is_some());
        store.compact(&c2.key).unwrap();
        store.index_mut().drop_row(&c2.key);
        let t_deadline = deadline();
        while fs::metadata(&store.record(&c2.key).unwrap().path)
            .unwrap()
            .len()
            != store.record(&c2.key).unwrap().header.row_segment
        {
            assert!(Instant::now() < t_deadline);
            store.poll(&mut Vec::new()).unwrap();
        }
        store.close().unwrap();
        drop(store);

        // Phase 3: Restart again with profile A + receive [A, B] and restore c3 across
        // profile A parent (c1) + compacted profile A middle (c2) + profile B leaf (c3).
        let mut store = open_store(profile_a, vec![profile_a, profile_b]);
        assert_eq!(store.index().len(), 3);
        assert!(!store.index().node(&c2.key).unwrap().row);
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c3.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c3.key,
                    pages: pages(200..210),
                    slot: StateSlotId(20),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline(), |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        for i in 0..10usize {
            assert_eq!(gpu.pages.lock().unwrap()[&(200 + i as u32)], expected_pages[i]);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&20], expected_rows[2]);
        store.close().unwrap();
        drop(store);

        // Phase 4: Restart with compression OFF (no receive profiles) prunes unreadable v4 files.
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let scanned = record::scan(
            &guard,
            &IDENTITY,
            &FINGERPRINT,
            PAGE_TOKENS,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        assert_eq!(scanned.len(), 3);
        for profiles in [
            vec![],
            vec![profile_a],
            vec![profile_b],
            vec![profile_b, profile_a],
        ] {
            DiskStore::assert_recovery_matches_profile_lists(&scanned, profiles);
        }
        let pool = SlabPool::new(layout.page_record_bytes, 16, 0).unwrap();
        let (raw_copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            scanned,
            Box::new(Staged::new(
                Some(pool),
                raw_copier,
                DiskThread::start("packed-disk-off").unwrap(),
            )),
        )
        .unwrap();
        assert_eq!(store.index().len(), 0);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn all_literal_disk_conversion_rejects_corrupted_literal_bytes() {
        use crate::shared::{
            packed::Checksum,
            wire::{
                PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };
        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 4096)];
        let key = PrefixKey {
            digest: [7u8; 16],
            consumed_tokens: PAGE_TOKENS,
        };
        let header = record::Header::new(
            &geometry,
            IDENTITY,
            FINGERPRINT,
            key,
            None,
            [0u8; 16],
            1,
            SystemTime::now(),
        )
        .unwrap();
        let page_bytes = vec![0x3Cu8; 4096];
        let row_bytes = vec![0xA5u8; 4096];
        let make_slots = |p: Vec<u8>, r: Vec<u8>| {
            vec![
                crate::codec_copy::CaptureSlot {
                    unit: PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: 0,
                        stored_rank: 0,
                        representation: Representation::Literal as i32,
                        original_length: 4096,
                        stored_length: 4096,
                        raw_xxh3: record::checksum(&page_bytes),
                        ..Default::default()
                    },
                    bytes: p,
                },
                crate::codec_copy::CaptureSlot {
                    unit: PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: 0,
                        representation: Representation::Literal as i32,
                        original_length: 4096,
                        stored_length: 4096,
                        raw_xxh3: record::checksum(&row_bytes),
                        ..Default::default()
                    },
                    bytes: r,
                },
            ]
        };
        // Intact literal slots convert cleanly to canonical raw v3.
        let ok = build_packed_write(
            JobId(1),
            PathBuf::from("/tmp/ok.tmp"),
            PathBuf::from("/tmp/ok.rec"),
            header.clone(),
            make_slots(page_bytes.clone(), row_bytes.clone()),
            true,
        );
        assert!(ok.is_ok(), "intact all-literal record must succeed: {ok:?}");

        // Flipping a byte in a literal page must fail with Checksum::Stored.
        let mut bad_p = page_bytes.clone();
        bad_p[123] ^= 0x01;
        let err = build_packed_write(
            JobId(2),
            PathBuf::from("/tmp/bad-page.tmp"),
            PathBuf::from("/tmp/bad-page.rec"),
            header.clone(),
            make_slots(bad_p, row_bytes.clone()),
            true,
        )
        .unwrap_err();
        assert_eq!(
            err.carried().and_then(|e| e.downcast_ref::<Checksum>()),
            Some(&Checksum::Stored)
        );

        // Flipping a byte in a literal row must also fail with Checksum::Stored.
        let mut bad_r = row_bytes.clone();
        bad_r[77] ^= 0x80;
        let err = build_packed_write(
            JobId(3),
            PathBuf::from("/tmp/bad-row.tmp"),
            PathBuf::from("/tmp/bad-row.rec"),
            header,
            make_slots(page_bytes.clone(), bad_r),
            true,
        )
        .unwrap_err();
        assert_eq!(
            err.carried().and_then(|e| e.downcast_ref::<Checksum>()),
            Some(&Checksum::Stored)
        );
    }

    #[test]
    fn packed_transfer_error_preserves_lookup_row_for_transient_errors_only() {
        let transient = Error::new("CUDA stream upload error");
        let io_other = Error::carrying(std::io::Error::new(
            std::io::ErrorKind::Other,
            "device busy",
        ));
        let stored_bad = Error::carrying(crate::shared::packed::Checksum::Stored);
        let orig_bad = Error::carrying(crate::shared::packed::Checksum::Original);
        let corrupt_pkt = Error::carrying(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated GKV1 packet",
        ));
        assert!(!is_packed_content_error(&transient));
        assert!(!is_packed_content_error(&io_other));
        assert!(is_packed_content_error(&stored_bad));
        assert!(is_packed_content_error(&orig_bad));
        assert!(is_packed_content_error(&corrupt_pkt));
    }

    #[test]
    fn staged_pump_all_prioritizes_inbound_ahead_of_outbound_and_maintenance() {
        let Some(directory) = test_directory("disk-store", "pump-priority") else {
            return;
        };
        let geometry = geometry();
        let h_in = history(PAGE_TOKENS);
        let in_header = header(&geometry, &h_in, PAGE_TOKENS, None);
        let in_path = directory.join(record::file_name(&in_header.key));
        let in_tmp = directory.join(record::temporary_name(&in_header.key));
        let h_out = history(2 * PAGE_TOKENS);
        let out_header = header(&geometry, &h_out, 2 * PAGE_TOKENS, None);
        let out_path = directory.join(record::file_name(&out_header.key));
        let out_tmp = directory.join(record::temporary_name(&out_header.key));
        let stale_path = directory.join("stale.ckpt");
        fs::write(&stale_path, vec![0u8; 4096]).unwrap();

        let mut pool = host_pool();
        let src_pages = page_slabs(&mut pool, in_header.tail_pages as usize, 10);
        let src_row = row_slab(&mut pool, 20);
        let out_pages = page_slabs(&mut pool, out_header.tail_pages as usize, 30);
        let out_row = row_slab(&mut pool, 40);
        let dst_pages = page_slabs(&mut pool, in_header.tail_pages as usize, 0);
        let dst_row = row_slab(&mut pool, 0);

        let mut staged = Staged::new(
            None,
            stopped_transfers(),
            DiskThread::start("pump-priority").unwrap(),
        );
        staged
            .write_from(
                JobId(1),
                in_header.clone(),
                in_tmp,
                in_path.clone(),
                addresses(&pool, &src_pages),
                Some(vec![pool.slot_address(src_row)]),
                None,
            )
            .unwrap();
        assert!(matches!(
            &transport_events(&mut staged, 1)[..],
            [TransportEvent::Stored {
                id: JobId(1),
                result: Ok(_),
                ..
            }]
        ));
        assert!(settled(&staged));

        // Saturate the disk queue bookkeeping so queued jobs wait for `pump_all`.
        staged.resources.disk_outstanding = disk::QUEUE_DEPTH;
        staged.unlink(JobId(10), stale_path.clone()).unwrap();
        staged
            .write_from(
                JobId(11),
                out_header.clone(),
                out_tmp,
                out_path.clone(),
                addresses(&pool, &out_pages),
                Some(vec![pool.slot_address(out_row)]),
                None,
            )
            .unwrap();
        staged
            .read_into(
                JobId(12),
                in_path.clone(),
                in_header.clone(),
                0,
                addresses(&pool, &dst_pages),
                Some(vec![pool.slot_address(dst_row)]),
            )
            .unwrap();
        assert_eq!(staged.maintenance.len(), 1);
        assert!(staged.outbound[&JobId(11)].file == TemporaryFile::Unsubmitted);
        assert!(staged.host_inbound[&JobId(12)].segments[0].state == FileState::Unopened);

        // First three freed slots go to inbound (Open, ReadPages, ReadRow).
        let mut submitted = 0usize;
        for expected_inbound in 1..=3 {
            staged.resources.disk_outstanding = disk::QUEUE_DEPTH - 1;
            staged.pump_all();
            submitted += 1;
            assert_eq!(staged.host_inbound[&JobId(12)].outstanding, expected_inbound);
            assert!(staged.host_inbound[&JobId(12)].segments[0].state == FileState::Opened);
            assert!(staged.outbound[&JobId(11)].file == TemporaryFile::Unsubmitted);
            assert_eq!(staged.maintenance.len(), 1);
        }

        // Next three freed slots go to outbound (Create, WritePages, WriteRow) before maintenance.
        for expected_outbound in 1..=3 {
            staged.resources.disk_outstanding = disk::QUEUE_DEPTH - 1;
            staged.pump_all();
            submitted += 1;
            assert_eq!(staged.outbound[&JobId(11)].outstanding, expected_outbound);
            assert!(staged.outbound[&JobId(11)].file == TemporaryFile::Creating);
            assert_eq!(staged.maintenance.len(), 1);
        }

        // Once inbound and outbound have no immediately submittable disk jobs, maintenance runs.
        staged.resources.disk_outstanding = disk::QUEUE_DEPTH - 1;
        staged.pump_all();
        submitted += 1;
        assert!(staged.maintenance.is_empty());

        // Restore actual in-flight count and let all three jobs complete cleanly.
        staged.resources.disk_outstanding = submitted;
        let events = transport_events(&mut staged, 3);
        assert!(events.iter().any(|e| matches!(
            e,
            TransportEvent::Fetched {
                id: JobId(12),
                result: Ok(_),
                ..
            }
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            TransportEvent::Stored {
                id: JobId(11),
                result: Ok(_),
                ..
            }
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            TransportEvent::Unlinked {
                id: JobId(10),
                result: Ok(())
            }
        )));
        assert!(settled(&staged));
        assert!(!stale_path.exists());
        assert!(out_path.is_file());
        staged.close().unwrap();
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn sustained_inbound_burst_still_drains_maintenance_and_reclaims_bytes() {
        let Some(directory) = test_directory("disk-store", "burst-maintenance") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let intake = crate::offload::intake_slots(&layout, 8);
        let pool = SlabPool::new(layout.page_record_bytes, intake + 64, intake).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("burst-maintenance").unwrap(),
            )),
        )
        .unwrap();

        const PAGES: u32 = 4;
        let mut ids = Ids::new();
        let mut histories = Vec::new();
        let mut keys = Vec::new();
        for index in 0..4u32 {
            let mut h = PrefixHistory::new(IDENTITY);
            h.append(
                &vec![index + 1; PAGES as usize * PAGE_TOKENS as usize],
                &[],
            )
            .unwrap();
            let base = index * PAGES;
            for page in 0..PAGES {
                gpu.pages.lock().unwrap().insert(
                    base + page,
                    vec![(index * 17 + page + 3) as u8; layout.page_record_bytes as usize],
                );
            }
            gpu.rows.lock().unwrap().insert(
                index,
                vec![(index * 29 + 7) as u8; layout.row_record_bytes as usize],
            );
            let ckpt = checkpoint(
                &mut ids,
                &h,
                PAGES as u64 * PAGE_TOKENS,
                None,
                pages(base..base + PAGES),
                PAGES as usize,
                StateSlotId(index),
            );
            keys.push(ckpt.key);
            histories.push(h);
            assert_eq!(store.store(&ckpt).unwrap(), StoreOutcome::Queued);
        }
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut stored_count = 0usize;
        while stored_count < 4 {
            let events = poll_until(&mut store, deadline, |e| {
                matches!(e, StoreEvent::Stored { .. })
            });
            for event in events {
                if let StoreEvent::Stored { result, .. } = event {
                    result.unwrap();
                    stored_count += 1;
                }
            }
        }
        let record_bytes = store.record(&keys[0]).unwrap().bytes;
        let unlinked_paths = [
            store.record(&keys[0]).unwrap().path.clone(),
            store.record(&keys[1]).unwrap().path.clone(),
        ];
        let close_unlink_path = store.record(&keys[3]).unwrap().path.clone();
        let limit = 4 * record_bytes;
        let budget = super::super::input::DiskBudget::new(limit, limit);
        store.set_limit(limit);
        store.share_budget(budget.clone());
        assert_eq!(store.free_retention_bytes(), 0);
        assert!(!budget.reserve_checkpoint(1));

        // Hold the disk queue full while queueing two unlinks and continuous inbound fetches
        // so every `pump_all` pass sees ready inbound work competing for one freed slot.
        store.transport.staged_mut().unwrap().resources.disk_outstanding = disk::QUEUE_DEPTH;
        for &victim in &keys[..2] {
            for node in store.index.remove(&victim, |_| false).unwrap() {
                store.unlink(node).unwrap();
            }
        }
        assert_eq!(store.pending_bytes(), 2 * record_bytes);
        assert_eq!(store.free_retention_bytes(), 2 * record_bytes);
        // Pending unlinks stay charged against the shared retention budget until completion.
        assert!(!store.make_room(1).unwrap());
        assert!(!budget.reserve_checkpoint(1));
        assert_eq!(store.transport.staged().unwrap().maintenance.len(), 2);

        let mut submitted = 0usize;
        let mut next_ticket_page = 100u32;
        let mut next_slot = 10u32;
        let enqueue_burst_fetches =
            |store: &mut DiskStore, next_page: &mut u32, next_slot: &mut u32| {
                while store.stats().inbound_in_flight < 4 {
                    let target = if store.stats().inbound_in_flight % 2 == 0 {
                        2
                    } else {
                        3
                    };
                    if store.inbound.values().any(|inb| inb.key == keys[target]) {
                        break;
                    }
                    let hit = store.lookup(&histories[target], 0, u64::MAX).unwrap();
                    let p = *next_page;
                    *next_page += PAGES;
                    let s = *next_slot;
                    *next_slot += 1;
                    store
                        .fetch(
                            hit,
                            InboundTicket {
                                key: keys[target],
                                pages: pages(p..p + PAGES),
                                slot: StateSlotId(s),
                            },
                        )
                        .unwrap();
                }
            };
        enqueue_burst_fetches(&mut store, &mut next_ticket_page, &mut next_slot);

        // Add host-buffer reads so inbound has more than `2 * MAINTENANCE_DEFER_LIMIT`
        // ready disk submissions waiting in `staged.host_inbound`.
        let mut host = host_pool();
        let keep_header = store.record(&keys[2]).unwrap().header.clone();
        let keep_path = store.record(&keys[2]).unwrap().path.clone();
        for extra in 0..8u64 {
            let dst_pages = page_slabs(&mut host, PAGES as usize, 0);
            let dst_row = row_slab(&mut host, 0);
            store
                .transport
                .staged_mut()
                .unwrap()
                .read_into(
                    JobId(500 + extra),
                    keep_path.clone(),
                    keep_header.clone(),
                    0,
                    addresses(&host, &dst_pages),
                    Some(vec![host.slot_address(dst_row)]),
                )
                .unwrap();
        }

        for pass in 1..=(MAINTENANCE_DEFER_LIMIT + 1) {
            let staged = store.transport.staged_mut().unwrap();
            staged.resources.disk_outstanding = disk::QUEUE_DEPTH - 1;
            staged.pump_all();
            submitted += 1;
            if pass <= MAINTENANCE_DEFER_LIMIT {
                assert_eq!(staged.maintenance.len(), 2, "early drain on pass {pass}");
            } else {
                assert_eq!(staged.maintenance.len(), 1);
            }
        }
        for pass in 1..=(MAINTENANCE_DEFER_LIMIT + 1) {
            let staged = store.transport.staged_mut().unwrap();
            staged.resources.disk_outstanding = disk::QUEUE_DEPTH - 1;
            staged.pump_all();
            submitted += 1;
            if pass <= MAINTENANCE_DEFER_LIMIT {
                assert_eq!(staged.maintenance.len(), 1, "early drain on pass {pass}");
            } else {
                assert!(staged.maintenance.is_empty());
            }
        }

        // Release real outstanding accounting and keep restores active while completions reclaim budget.
        store.transport.staged_mut().unwrap().resources.disk_outstanding = submitted;
        while store.pending_bytes() > 0 || store.stats().inbound_in_flight > 0 {
            assert!(Instant::now() < deadline, "burst maintenance reclamation stalled");
            let mut events = Vec::new();
            store.poll(&mut events).unwrap();
            if store.pending_bytes() > 0 {
                enqueue_burst_fetches(&mut store, &mut next_ticket_page, &mut next_slot);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        while !settled(store.transport.staged().unwrap()) {
            assert!(Instant::now() < deadline, "staged host reads stalled");
            let mut ignored = Vec::new();
            store.transport.poll(&mut ignored).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }

        assert_eq!(store.pending_bytes(), 0);
        assert_eq!(store.free_retention_bytes(), 2 * record_bytes);
        assert!(store.make_room(2 * record_bytes).unwrap());
        assert!(budget.reserve_checkpoint(record_bytes));
        for path in &unlinked_paths {
            assert!(!path.exists(), "{} still exists after unlink", path.display());
        }

        // Verify `store.close()` drains queued maintenance alongside an active restore.
        let hit = store.lookup(&histories[2], 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: keys[2],
                    pages: pages(next_ticket_page..next_ticket_page + PAGES),
                    slot: StateSlotId(next_slot),
                },
            )
            .unwrap();
        for node in store.index.remove(&keys[3], |_| false).unwrap() {
            store.unlink(node).unwrap();
        }
        assert_eq!(store.transport.staged().unwrap().maintenance.len(), 1);
        store.close().unwrap();
        assert!(!close_unlink_path.exists());
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn integrated_two_window_intake_serializes_concurrent_unique_prefix_restores() {
        let Some(directory) = test_directory("disk-store", "two-window-burst") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let bounded_slots = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, bounded_slots, bounded_slots).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start("two-window-burst").unwrap(),
            )),
        )
        .unwrap();

        // Each prefix spans two windows (`WINDOW_PAGES + 8`), so four concurrent restores
        // require eight windows and serialize through `intake_slots(&layout, 1)`.
        const PREFIXES: usize = 4;
        const PAGES: usize = WINDOW_PAGES + 8;
        let page_fill = |prefix: usize, page: u32| ((prefix as u32 * 31 + page * 7 + 5) % 251) as u8;
        let row_fill = |prefix: usize| (prefix as u8).wrapping_mul(37).wrapping_add(9);
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut ids = Ids::new();
        let mut entries = Vec::with_capacity(PREFIXES);

        for prefix in 0..PREFIXES {
            let mut h = PrefixHistory::new(IDENTITY);
            h.append(&vec![(prefix + 11) as u32; PAGES * PAGE_TOKENS as usize], &[])
                .unwrap();
            let base = (prefix * PAGES) as u32;
            for page in 0..PAGES as u32 {
                gpu.pages.lock().unwrap().insert(
                    base + page,
                    vec![page_fill(prefix, page); layout.page_record_bytes as usize],
                );
            }
            gpu.rows.lock().unwrap().insert(
                prefix as u32,
                vec![row_fill(prefix); layout.row_record_bytes as usize],
            );
            let ckpt = checkpoint(
                &mut ids,
                &h,
                PAGES as u64 * PAGE_TOKENS,
                None,
                pages(base..base + PAGES as u32),
                PAGES,
                StateSlotId(prefix as u32),
            );
            assert_eq!(store.store(&ckpt).unwrap(), StoreOutcome::Queued);
            assert!(matches!(
                &poll_until(&mut store, deadline, |e| matches!(e, StoreEvent::Stored { .. }))[..],
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
            entries.push((h, ckpt.key));
        }

        for (prefix, (h, key)) in entries.iter().enumerate() {
            let hit = store.lookup(h, 0, u64::MAX).unwrap();
            let dst_base = 1000 + (prefix * PAGES) as u32;
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: *key,
                        pages: pages(dst_base..dst_base + PAGES as u32),
                        slot: StateSlotId(100 + prefix as u32),
                    },
                )
                .unwrap();
        }
        assert_eq!(store.stats().inbound_in_flight, PREFIXES);

        let mut completed = 0usize;
        while completed < PREFIXES {
            for event in poll_until(&mut store, deadline, |e| {
                matches!(e, StoreEvent::Fetched { .. })
            }) {
                if let StoreEvent::Fetched { result, .. } = event {
                    result.unwrap();
                    completed += 1;
                }
            }
        }
        assert_eq!(store.stats().fetch_failed, 0);
        assert_eq!(
            store.transport.staged().unwrap().pool().unwrap().free_slots(),
            bounded_slots
        );

        let (gpu_pages, gpu_rows) = (gpu.pages.lock().unwrap(), gpu.rows.lock().unwrap());
        for prefix in 0..PREFIXES {
            let dst_base = 1000 + (prefix * PAGES) as u32;
            for page in 0..PAGES as u32 {
                assert_eq!(
                    gpu_pages[&(dst_base + page)],
                    vec![page_fill(prefix, page); layout.page_record_bytes as usize]
                );
            }
            assert_eq!(
                gpu_rows[&(100 + prefix as u32)],
                vec![row_fill(prefix); layout.row_record_bytes as usize]
            );
        }
        drop((gpu_pages, gpu_rows));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    fn disk_accounting(store: &DiskStore) -> (usize, u64, usize, u64) {
        let stats = store.stats();
        (
            stats.disk_records,
            stats.disk_bytes,
            stats.disk_reserved_records,
            stats.disk_reserved_bytes,
        )
    }

    fn last_job_id(log: &Rc<RefCell<Log>>) -> JobId {
        match log.borrow().calls.last().expect("expected transport call") {
            Call::Empty { id, .. }
            | Call::Store { id, .. }
            | Call::Fetch { id, .. }
            | Call::Truncate { id, .. }
            | Call::Unlink { id, .. } => *id,
        }
    }

    fn parent_child_store(
        parent_row: bool,
    ) -> (PrefixHistory, Header, Header, DiskStore, Rc<RefCell<Log>>) {
        let full = history(192);
        let parent_header = if parent_row {
            endpoint_header(&geometry(), &full, 64, None)
        } else {
            header(&geometry(), &full, 64, None)
        };
        let child_header = endpoint_header(&geometry(), &full, 128, Some(64));
        let (store, log) = store_with(
            vec![
                scanned(&directory(), parent_header.clone(), 0, parent_row),
                scanned(
                    &directory(),
                    child_header.clone(),
                    u64::from(parent_row),
                    true,
                ),
            ],
            1 << 30,
        );
        (full, parent_header, child_header, store, log)
    }

    #[test]
    fn stats_separate_reserved_from_committed_across_commit_compaction_and_removal() {
        let full = history(1200);
        let key = full.key_at(640).unwrap();
        let bucket = full.bucket_at(640).unwrap();
        let (mut store, log) = store_with(Vec::new(), 1 << 30);
        let directory = store.directory().to_path_buf();

        // Reserve without committing: counted only as reserved.
        let (header, _, _) = store
            .reserve_capture(
                key,
                None,
                bucket,
                10,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap()
            .unwrap();
        let full_len = header.length_with_row();
        assert_eq!(disk_accounting(&store), (0, 0, 1, full_len));

        // Commit: moves from reserved to committed.
        store.commit_record(key, Ok(full_len), None).unwrap();
        assert_eq!(disk_accounting(&store), (1, full_len, 0, 0));
        assert_eq!(store.stats().disk_bytes, store.used());

        // Compact row segment, then simulate failed truncate restoring the bytes.
        store.compact(&key).unwrap();
        assert_eq!(store.stats().disk_bytes, header.row_segment);
        assert_eq!(store.used(), header.row_segment);
        let events = complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(1),
                result: Err("io error".into()),
            },
            &mut store,
        );
        assert!(events.is_empty());
        assert_eq!(store.stats().disk_bytes, full_len);
        assert_eq!(store.used(), full_len);

        // Successful compact followed by removal drops committed counts to zero.
        store.compact(&key).unwrap();
        let events = complete(
            &log,
            TransportEvent::Truncated {
                id: JobId(2),
                result: Ok(()),
            },
            &mut store,
        );
        assert!(events.is_empty());
        assert_eq!(store.stats().disk_bytes, header.row_segment);

        store.expire(key).unwrap();
        assert_eq!(disk_accounting(&store), (0, 0, 0, 0));
        assert_eq!(store.used(), 0);
        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn unlink_failure_on_first_cascaded_node_keeps_disk_accounting_exact() {
        let (_full, parent_header, child_header, mut store, log) = parent_child_store(false);
        let parent_len = parent_header.row_segment;
        let child_len = child_header.length_with_row();
        let directory = store.directory().to_path_buf();

        assert_eq!(disk_accounting(&store), (2, parent_len + child_len, 0, 0));
        assert_eq!(store.used(), parent_len + child_len);

        // Fail the first unlink in the 2-node cascade (the leaf); the newly childless
        // page-only parent must still be unlinked and all four gauges must match the index.
        log.borrow_mut().fail_next_unlink = true;
        let err = store.expire(child_header.key).unwrap_err();
        assert!(err.to_string().contains("unlink submission failed"), "{err}");

        assert_eq!(disk_accounting(&store), (0, 0, 0, 0));
        // The failed leaf unlink retains its budget charge; the succeeded parent unlink releases its charge.
        assert_eq!(store.used(), child_len);
        assert_eq!(
            log.borrow()
                .calls
                .iter()
                .filter(|c| matches!(c, Call::Unlink { .. }))
                .count(),
            2
        );
        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn store_invalidated_unlink_failure_on_first_cascaded_node_keeps_disk_accounting_exact() {
        let (full, parent_header, child_header, mut store, log) = parent_child_store(false);
        let parent_len = parent_header.row_segment;
        let child_len = child_header.length_with_row();
        let directory = store.directory().to_path_buf();

        // Start a replacement of the leaf (same key with upgraded capture role).
        let mut ids = Ids::new();
        let mut replacement = checkpoint(
            &mut ids,
            &full,
            128,
            Some(64),
            pages(0..2),
            1,
            StateSlotId(1),
        );
        replacement.capture_role = crate::CaptureRole::Message;
        assert_eq!(store.store(&replacement).unwrap(), StoreOutcome::Queued);
        let job_id = last_job_id(&log);

        // Fail the first unlink when StoreInvalidated cascades across the leaf and its
        // newly childless page-only parent.
        log.borrow_mut().fail_next_unlink = true;
        let events = complete(
            &log,
            TransportEvent::StoreInvalidated {
                id: job_id,
                error: invalid("rank 1: disk full"),
            },
            &mut store,
        );
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { key, result: Err(_), .. }] if *key == child_header.key
        ));

        assert_eq!(disk_accounting(&store), (0, 0, 0, 0));
        // The parent's unlink succeeded and released its budget; the leaf's failed unlink kept its charge.
        assert_eq!(store.used(), child_len);
        assert!(store.used() < parent_len + child_len);
        assert_eq!(
            log.borrow()
                .calls
                .iter()
                .filter(|c| matches!(c, Call::Unlink { .. }))
                .count(),
            2
        );
        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn local_replacement_dir_sync_failure_emits_store_invalidated_and_evicts_record() {
        let Some(directory) = test_directory("disk-store", "replace-dir-sync-fail") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let slots = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(layout.page_record_bytes, slots, slots).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let fail_dir_sync = directory.join("fail-dir-sync");
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let mut store = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                copier,
                DiskThread::start_with_faults(
                    "replace-dir-sync-fail",
                    disk::Faults {
                        fail_dir_sync: Some(fail_dir_sync.clone()),
                        ..disk::Faults::default()
                    },
                )
                .unwrap(),
            )),
        )
        .unwrap();

        let full = history(128);
        for page in 0..2u32 {
            gpu.pages.lock().unwrap().insert(
                page,
                vec![(page as u8).wrapping_add(17); layout.page_record_bytes as usize],
            );
        }
        gpu.rows
            .lock()
            .unwrap()
            .insert(0, vec![0x42; layout.row_record_bytes as usize]);

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut ids = Ids::new();
        let initial = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(0));
        assert_eq!(store.store(&initial).unwrap(), StoreOutcome::Queued);
        assert!(matches!(
            &poll_until(&mut store, deadline, |e| matches!(e, StoreEvent::Stored { .. }))[..],
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        let path = directory.join(record::file_name(&initial.key));
        assert!(path.exists());
        assert!(store.lookup(&full, 0, u64::MAX).is_some());

        // Arm post-rename directory-sync failure and start an actual replacement of the key.
        fs::write(&fail_dir_sync, b"fail").unwrap();
        let mut replacement =
            checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(0));
        replacement.capture_role = crate::CaptureRole::Message;
        assert_eq!(store.store(&replacement).unwrap(), StoreOutcome::Queued);

        // Poll transport events directly so we assert `StoreInvalidated` is emitted by `Staged`.
        let mut saw_invalidated = false;
        let mut store_events = Vec::new();
        while !saw_invalidated {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for replacement StoreInvalidated"
            );
            let mut transport_events = Vec::new();
            store.poll_transport(&mut transport_events).unwrap();
            for event in transport_events {
                if matches!(event, TransportEvent::StoreInvalidated { .. }) {
                    saw_invalidated = true;
                }
                store.apply(event, &mut store_events);
            }
            if !saw_invalidated {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(saw_invalidated);
        assert!(matches!(
            store_events.as_slice(),
            [StoreEvent::Stored { key, result: Err(_), .. }] if *key == initial.key
        ));
        // Drain the follow-up unlink maintenance submitted by `finish_record`.
        while store.pending_bytes() > 0 {
            assert!(Instant::now() < deadline, "timed out draining follow-up unlink");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }

        assert!(
            !path.exists(),
            "post-rename directory-sync failure removed the replaced file"
        );
        assert!(
            store.index().node(&initial.key).is_none(),
            "invalidated leaf must be removed instead of reinstated as ready"
        );
        assert!(store.lookup(&full, 0, u64::MAX).is_none());
        assert_eq!(disk_accounting(&store), (0, 0, 0, 0));
        assert_eq!(store.used(), 0);
        store.assert_disk_accounting();

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn paired_truncate_and_unlink_failures_retain_full_budget_in_both_orders() {
        let full = history(192);
        let parent_header = endpoint_header(&geometry(), &full, 64, None);
        let full_len = parent_header.length_with_row();
        let short_len = parent_header.row_segment;
        let row_len = full_len - short_len;
        assert!(row_len > 0);

        // Exercise both completion orders when both truncate and unlink fail, plus mixed outcomes.
        for (truncate_first, truncate_ok, unlink_ok, expected_used) in [
            (true, false, false, full_len),
            (false, false, false, full_len),
            (true, true, false, short_len),
            (false, true, false, short_len),
            (true, false, true, 0),
            (false, false, true, 0),
        ] {
            let (mut store, log) = store_with(
                vec![scanned(&directory(), parent_header.clone(), 0, true)],
                full_len,
            );
            let directory = store.directory().to_path_buf();
            let budget = super::super::input::DiskBudget::new(full_len, full_len);
            store.share_budget(budget.clone());

            store.compact(&parent_header.key).unwrap();
            let truncate_id = last_job_id(&log);
            let removed = store.index.remove(&parent_header.key, |_| false).unwrap();
            store.unlink_batch(removed).unwrap();
            let unlink_id = last_job_id(&log);

            assert_eq!(store.used(), 0);
            assert_eq!(store.pending_bytes(), full_len);
            assert!(!budget.reserve_checkpoint(1));

            let truncate_event = TransportEvent::Truncated {
                id: truncate_id,
                result: if truncate_ok {
                    Ok(())
                } else {
                    Err(invalid("truncate failed"))
                },
            };
            let unlink_event = TransportEvent::Unlinked {
                id: unlink_id,
                result: if unlink_ok {
                    Ok(())
                } else {
                    Err(invalid("unlink failed"))
                },
            };
            if truncate_first {
                complete(&log, truncate_event, &mut store);
                complete(&log, unlink_event, &mut store);
            } else {
                complete(&log, unlink_event, &mut store);
                complete(&log, truncate_event, &mut store);
            }

            assert!(store.maintenance.is_empty());
            assert_eq!(store.pending_bytes(), 0);
            assert_eq!(
                store.used(),
                expected_used,
                "case (truncate_first={truncate_first}, truncate_ok={truncate_ok}, unlink_ok={unlink_ok})"
            );
            assert_eq!(disk_accounting(&store), (0, 0, 0, 0));
            store.assert_disk_accounting();
            let free = full_len - expected_used;
            if free > 0 {
                assert!(budget.reserve_checkpoint(free));
            }
            assert!(!budget.reserve_checkpoint(1));

            drop(store);
            let _ = fs::remove_dir_all(directory);
        }
    }

    #[test]
    fn row_only_fetch_does_not_train_bulk_inbound_rate() {
        let full = history(200);
        let record_header = header(&geometry(), &full, 150, None);
        let (mut store, log) = store_with(
            vec![scanned(&directory(), record_header.clone(), 0, true)],
            1 << 30,
        );
        let directory = store.directory().to_path_buf();
        let initial_rate = store.stats().inbound_rate;
        assert_eq!(initial_rate, INITIAL_STAGED_DISK_RATE);

        // Resident=128 covers both complete 64-token pages of the 150-token record, yielding a
        // row-only restore (`hit.pages == 0`).
        let row_hit = store.lookup(&full, 128, u64::MAX).unwrap();
        assert_eq!(row_hit.pages, 0);
        store
            .fetch(
                row_hit,
                InboundTicket {
                    key: record_header.key,
                    pages: Vec::new(),
                    slot: StateSlotId(0),
                },
            )
            .unwrap();
        let row_fetch_id = last_job_id(&log);
        std::thread::sleep(Duration::from_millis(5));
        complete(
            &log,
            TransportEvent::Fetched {
                id: row_fetch_id,
                result: Ok(store.layout().row_record_bytes),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        assert_eq!(
            store.stats().inbound_rate,
            initial_rate,
            "row-only restore must not update bulk inbound_rate"
        );

        // A page-bearing restore still observes and updates `inbound_rate`.
        let page_hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(page_hit.pages, 2);
        let logical_bytes = page_hit.bytes;
        store
            .fetch(
                page_hit,
                InboundTicket {
                    key: record_header.key,
                    pages: pages(0..2),
                    slot: StateSlotId(1),
                },
            )
            .unwrap();
        let page_fetch_id = last_job_id(&log);
        std::thread::sleep(Duration::from_millis(5));
        complete(
            &log,
            TransportEvent::Fetched {
                id: page_fetch_id,
                result: Ok(logical_bytes),
                excluded_wait: Duration::ZERO,
            },
            &mut store,
        );
        assert_ne!(
            store.stats().inbound_rate,
            initial_rate,
            "page-bearing restore should observe bulk inbound_rate"
        );

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn pending_reclaim_blocks_readmission_until_maintenance_completes() {
        let (full, root_header, child_header, mut store, log) = parent_child_store(true);
        let directory = store.directory().to_path_buf();
        let mut ids = Ids::new();

        // Case 1: Eviction/expiry removes the index entry while its unlink is still pending.
        // Re-admission via `store()` or `reserve_capture()` must be deferred without leaking
        // pins, reservations, or issuing an outbound write ahead of the queued unlink.
        store.expire(child_header.key).unwrap();
        assert!(store.index().node(&child_header.key).is_none());
        assert!(store.has_pending_reclaim(child_header.key));
        let unlink_id = *store.maintenance.keys().next().unwrap();

        let calls_before = log.borrow().calls.len();
        let readmit = checkpoint(
            &mut ids,
            &full,
            128,
            Some(64),
            pages(0..2),
            1,
            StateSlotId(1),
        );
        assert_eq!(
            store.store(&readmit).unwrap(),
            StoreOutcome::Retry(StoreReason::Inflight)
        );
        assert!(
            store
                .reserve_capture(
                    child_header.key,
                    Some(root_header.key),
                    child_header.bucket,
                    1,
                    true,
                    true,
                    crate::CaptureRole::Endpoint,
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(log.borrow().calls.len(), calls_before);
        assert!(!store.index().node(&root_header.key).unwrap().pinned());
        store.assert_disk_accounting();

        // Completing the unlink clears the pending reclaim and allows re-admission.
        complete(
            &log,
            TransportEvent::Unlinked {
                id: unlink_id,
                result: Ok(()),
            },
            &mut store,
        );
        assert!(!store.has_pending_reclaim(child_header.key));
        assert_eq!(store.store(&readmit).unwrap(), StoreOutcome::Queued);
        let write_id = last_job_id(&log);
        complete(
            &log,
            TransportEvent::Stored {
                id: write_id,
                result: Ok(child_header.length_with_row()),
                header: None,
            },
            &mut store,
        );

        // Case 2: Both a Truncate and a paired Unlink are pending for the same key.
        // Re-admission must stay blocked until BOTH maintenance replies complete.
        store.compact(&child_header.key).unwrap();
        store.index_mut().drop_row(&child_header.key);
        let truncate_id = *store.maintenance.keys().next().unwrap();
        store.expire(child_header.key).unwrap();
        let paired_unlink_id = *store
            .maintenance
            .keys()
            .find(|&&id| id != truncate_id)
            .unwrap();
        assert!(store.has_pending_reclaim(child_header.key));

        // After only the unlink finishes, the paired truncate is still pending -> still blocked.
        complete(
            &log,
            TransportEvent::Unlinked {
                id: paired_unlink_id,
                result: Ok(()),
            },
            &mut store,
        );
        assert!(store.has_pending_reclaim(child_header.key));
        assert_eq!(
            store.store(&readmit).unwrap(),
            StoreOutcome::Retry(StoreReason::Inflight)
        );
        assert!(
            store
                .reserve_capture(
                    child_header.key,
                    Some(root_header.key),
                    child_header.bucket,
                    1,
                    true,
                    true,
                    crate::CaptureRole::Endpoint,
                )
                .unwrap()
                .is_none()
        );

        // Once the paired truncate also finishes, re-admission succeeds cleanly.
        complete(
            &log,
            TransportEvent::Truncated {
                id: truncate_id,
                result: Ok(()),
            },
            &mut store,
        );
        assert!(!store.has_pending_reclaim(child_header.key));
        assert_eq!(store.store(&readmit).unwrap(), StoreOutcome::Queued);
        store.assert_disk_accounting();

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn failed_pre_rename_replacement_after_failed_truncate_does_not_readvertise_row() {
        let full = history(192);
        let record_header = endpoint_header(&geometry(), &full, 128, None);
        let key = record_header.key;
        let full_len = record_header.length_with_row();
        let (mut store, log) = store_with(
            vec![scanned(&directory(), record_header.clone(), 0, true)],
            1 << 30,
        );
        let directory = store.directory().to_path_buf();

        // Compact withdraws the row logically, then a failed truncate restores full
        // physical byte charge while leaving `node.row == false`.
        store.compact(&key).unwrap();
        store.index_mut().drop_row(&key);
        let truncate_id = *store.maintenance.keys().next().unwrap();
        complete(
            &log,
            TransportEvent::Truncated {
                id: truncate_id,
                result: Err(invalid("rank 1: truncate io error")),
            },
            &mut store,
        );
        assert_eq!(store.record(&key).unwrap().bytes, full_len);
        assert!(!store.index().node(&key).unwrap().row);
        assert!(store.lookup(&full, 0, u64::MAX).is_none());

        // Start a replacement of the withdrawn-row key, then fail it pre-rename.
        let mut ids = Ids::new();
        let replacement = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
        assert_eq!(store.store(&replacement).unwrap(), StoreOutcome::Queued);
        let store_id = last_job_id(&log);
        let events = complete(
            &log,
            TransportEvent::Stored {
                id: store_id,
                result: Err(invalid("pre-rename write failure")),
                header: None,
            },
            &mut store,
        );
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { key: event_key, result: Err(_), .. }] if *event_key == key
        ));

        // Rollback preserves readiness and physical byte charge, but must NOT
        // reconstruct `node.row = true` from `old.bytes` or re-advertise the row.
        let node = store.index().node(&key).unwrap();
        assert!(node.ready);
        assert!(!node.row);
        assert_eq!(node.location.bytes, full_len);
        assert!(store.lookup(&full, 0, u64::MAX).is_none());
        let stats = store.stats();
        assert_eq!((stats.disk_records, stats.disk_bytes), (1, full_len));
        store.assert_disk_accounting();

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_only_unprofitable_checkpoint_returns_unprofitable_without_writing() {
        let (mut store, log) = store_with(Vec::new(), 1 << 30);
        let directory = store.directory().to_path_buf();
        let full = history(256);
        let mut ids = Ids::new();

        // Raw record size = 1 * 16 KiB + 4 KiB = 20 KiB -> ~6.8 us at 3 GB/s.
        // With prefill_saved_ns = 10_000 ns (half = 5 us), disk-only store rejects as Unprofitable.
        let mut short = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        short.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&short).unwrap(), StoreOutcome::Unprofitable);
        assert!(log.borrow().calls.is_empty());
        assert!(!store.index().contains(&short.key));
        let stats = store.stats();
        assert_eq!(stats.disk_records, 0);
        assert_eq!(stats.disk_reserved_records, 0);
        assert_eq!(stats.store_skipped, 1);
        assert_eq!(stats.spill_skipped_unprofitable, [1, 0]);
        assert_eq!(
            stats.spill_skipped_unprofitable_bytes,
            [PAGE_RECORD + ROW_RECORD, 0]
        );
        store.assert_disk_accounting();

        // A profitable checkpoint is queued and written normally.
        let mut long = checkpoint(&mut ids, &full, 192, None, pages(0..3), 3, StateSlotId(2));
        long.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&long).unwrap(), StoreOutcome::Queued);
        assert_eq!(log.borrow().calls.len(), 1);

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_store_spill_eligible_nvme_excludes_row_bytes_when_row_is_absent() {
        let (store, _log) = store_with(Vec::new(), 1 << 30);
        let directory = store.directory().to_path_buf();
        let full = history(128);
        let mut ids = Ids::new();

        // 1 page (16 KiB) + row (4 KiB) = 20 KiB -> ~6.83 us at 3 GB/s.
        // 1 page only (16 KiB)          = 16 KiB -> ~5.46 us at 3 GB/s.
        // With prefill_saved_ns = 12_000 ns (half = 6.0 us): unprofitable with row, profitable without.
        let mut cp = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        cp.prefill_saved_ns = 12_000;
        assert_eq!(
            store.spill_eligible_nvme(&cp, true),
            (false, PAGE_RECORD + ROW_RECORD)
        );
        assert_eq!(store.spill_eligible_nvme(&cp, false), (true, PAGE_RECORD));

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_store_pool_spill_gate_keeps_pool_unprofitable_record_on_nvme_and_evicts_locally() {
        use crate::store::TierStore;

        let full = history(256);
        let mut ids = Ids::new();
        let header_size = endpoint_header(&geometry(), &full, 64, None).length_with_row();
        // Limit fits exactly one 1-page record so storing a second record forces space pressure.
        let (mut store, log) = store_with(Vec::new(), header_size);
        let directory = store.directory().to_path_buf();
        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        store.announce_to(announcer);
        store.set_spill(true);
        // Remote pool at 400 MB/s (slow) vs local NVMe at 3 GB/s:
        // 1 page (16 KiB) + row (4 KiB) = 20 KiB:
        // - local NVMe @ 3 GB/s: ~6.8 us -> profitable at prefill_saved_ns = 40_000 ns (half = 20 us)
        // - remote pool @ 400 MB/s: ~51.2 us -> unprofitable at prefill_saved_ns = 40_000 ns!
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 400_000_000.0,
        }));

        let mut cp1 = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        cp1.prefill_saved_ns = 40_000;
        assert_eq!(store.store(&cp1).unwrap(), StoreOutcome::Queued);
        let write1 = last_job_id(&log);
        complete(
            &log,
            TransportEvent::Stored {
                id: write1,
                result: Ok(header_size),
                header: None,
            },
            &mut store,
        );
        store.flush_announcements();
        assert!(!store.spill_eligible_pool(cp1.key));

        // Retirement / maintenance must NOT hand the pool-unprofitable record to the pool.
        assert!(!store.retire_for(header_size));
        assert!(store.take_retiring().is_empty());
        assert!(store.index().contains(&cp1.key));
        assert_eq!(store.stats().spill_skipped_unprofitable, [0, 0]);

        // Storing a second NVMe-profitable record forces local NVMe eviction of `cp1` instead of
        // retiring `cp1` to the slow pool, and counts the skipped pool spill once.
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(&vec![999u32; 64], &[]).unwrap();
        let mut cp2 = checkpoint(&mut ids, &h2, 64, None, pages(1..2), 1, StateSlotId(2));
        cp2.prefill_saved_ns = 40_000;
        assert_eq!(store.store(&cp2).unwrap(), StoreOutcome::Queued);
        assert!(store.take_retiring().is_empty());
        assert!(!store.index().contains(&cp1.key));
        assert_eq!(store.stats().spill_skipped_unprofitable, [0, 1]);
        assert_eq!(
            store.stats().spill_skipped_unprofitable_bytes,
            [0, PAGE_RECORD + ROW_RECORD]
        );
        store.assert_disk_accounting();

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_store_remove_uncharged_preserves_rowless_committed_parent_without_unlink() {
        let full = history(192);
        let parent_header = endpoint_header(&geometry(), &full, 64, None);
        let parent_key = parent_header.key;
        let child_key = full.key_at(128).unwrap();
        let child_bucket = full.bucket_at(128).unwrap();
        let (mut store, log) = store_with(
            vec![scanned(&directory(), parent_header.clone(), 0, false)],
            1 << 30,
        );
        let directory = store.directory().to_path_buf();

        // Durable committed parent has no row (`row == false`) and real disk bytes.
        assert!(store.index().node(&parent_key).unwrap().ready);
        assert!(!store.index().node(&parent_key).unwrap().row);
        assert!(store.index().node(&parent_key).unwrap().location.bytes > 0);

        // Attach an uncharged DRAM-only shadow leaf below the rowless committed parent.
        assert!(
            store
                .reserve_capture(
                    child_key,
                    Some(parent_key),
                    child_bucket,
                    1,
                    true,
                    false,
                    crate::CaptureRole::Endpoint,
                )
                .unwrap()
                .is_some()
        );
        let calls_before = log.borrow().calls.len();
        // Uncharged shadow has no disk reservation and must not inflate reserved gauges.
        assert_eq!(store.stats().disk_reserved_records, 0);
        assert_eq!(store.stats().disk_reserved_bytes, 0);
        store.assert_disk_accounting();

        // Removing the uncharged shadow must remove ONLY the child with ZERO unlink I/O
        // and leave the rowless committed parent completely intact.
        assert!(store.remove_uncharged(&child_key).unwrap());
        assert!(!store.index().contains(&child_key));
        assert!(store.index().contains(&parent_key));
        assert!(store.index().node(&parent_key).unwrap().ready);
        assert_eq!(log.borrow().calls.len(), calls_before);
        assert_eq!(store.stats().disk_records, 1);
        assert_eq!(store.stats().disk_reserved_records, 0);
        assert_eq!(store.stats().disk_reserved_bytes, 0);
        store.assert_disk_accounting();

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_store_packed_record_pool_profitability_uses_logical_bytes() {
        use crate::shared::wire::{
            PackedOffer, PackedUnit,
            packed_unit::{Kind, Representation},
        };
        use crate::store::TierStore;

        let full = history(128);
        let base = endpoint_header(&geometry(), &full, 64, None);
        let packed_header = base
            .with_packed(PackedOffer {
                first_page: 0,
                units: vec![
                    PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: 0,
                        stored_rank: 0,
                        representation: Representation::Packet as i32,
                        profile: vec![0x42; 32],
                        original_length: PAGE_RECORD,
                        stored_length: 128,
                        replicas: Vec::new(),
                        stored_crc: 1,
                        original_crc: 2,
                        raw_xxh3: 0,
                    },
                    PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: 0,
                        representation: Representation::Packet as i32,
                        profile: vec![0x42; 32],
                        original_length: ROW_RECORD,
                        stored_length: 128,
                        replicas: Vec::new(),
                        stored_crc: 3,
                        original_crc: 4,
                        raw_xxh3: 0,
                    },
                ],
            })
            .unwrap();
        let key = packed_header.key;
        let (mut store, _log) = store_with_profiles(
            vec![scanned(&directory(), packed_header, 0, true)],
            1 << 30,
            vec![[0x42; 32]],
        );
        let directory = store.directory().to_path_buf();

        // Logical size is PAGE_RECORD + ROW_RECORD (20 KiB); compressed payload is 256 B.
        // At 1 MB/s logical pool rate:
        // - logical restore takes 20.48 ms -> unprofitable for prefill_saved_ns = 10 ms (half = 5 ms)
        // - compressed size (256 B) would falsely estimate 0.256 ms and pass!
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));
        store.index_mut().set_prefill_saved_ns(&key, 10_000_000);
        assert_eq!(
            store.pool_chain_bytes_for_node(store.index().node(&key).unwrap()),
            PAGE_RECORD + ROW_RECORD
        );
        assert!(!store.spill_eligible_pool(key));

        drop(store);
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn rowless_nvme_leaf_cascade_unlinks_local_file_on_move() {
        use crate::pool::{
            PoolPort, PutOutcome, PutRefusal, PutRequest, PutSource, cascade::Cascade,
        };

        let Some(dir) = test_directory("disk", "rowless-nvme-cascade-unlink") else {
            return;
        };
        let full = history(4 * PAGE_TOKENS);
        let mut a = endpoint_header(&geometry(), &full, 2 * PAGE_TOKENS, None);
        let mut b = endpoint_header(&geometry(), &full, 4 * PAGE_TOKENS, Some(2 * PAGE_TOKENS));
        write_record(&dir, &mut a, 1);
        write_record(&dir, &mut b, 2);
        let b_path = dir.join(record::file_name(&b.key));
        fs::OpenOptions::new()
            .write(true)
            .open(&b_path)
            .unwrap()
            .set_len(b.row_segment)
            .unwrap();

        let log = Rc::new(RefCell::new(Log::default()));
        let mut store = DiskStore::new(
            crate::testing::directory_lock(&dir).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry(),
            vec![
                scanned(&dir, a.clone(), 0, true),
                scanned(&dir, b.clone(), 1, false),
            ],
            Box::new(Recorder(log.clone())),
        )
        .unwrap();

        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_records(announcer.clone());
        let initial = announcer.take_batch(32).unwrap();
        assert_eq!(initial.len(), 2);
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));
        // Root A is unprofitable (1 ms vs 36 ms); rowless leaf B is profitable (1 s).
        store.index_mut().set_prefill_saved_ns(&a.key, 1_000_000);
        store
            .index_mut()
            .set_prefill_saved_ns(&b.key, 1_000_000_000);

        // Pin disk limit to current usage so `retire_for(1)` must spill a record to make room.
        let used = store.used();
        store.set_limit(used);
        assert!(store.retire_for(1));
        assert!(store.held.contains_key(&b.key));

        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: PoolTier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req
                    .ancestor_keys
                    .iter()
                    .copied()
                    .find(|k| self.held.contains(k));
                if linked.is_none() && !req.row {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                let first_page = linked.map_or(0, |p| (p.consumed_tokens / PAGE_TOKENS) as u32);
                let tail_pages = req.chain_pages as u32 - first_page;
                let PutSource::Host(mut bytes) = req.source;
                let len = tail_pages as usize * PAGE_RECORD as usize
                    + usize::from(req.row) * ROW_RECORD as usize;
                let mut dst = vec![0u8; len];
                bytes.fill(u64::from(first_page), tail_pages, req.row, &mut dst)?;
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: len as u64,
                        pages: tail_pages as u64,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        let mut mgr = ColdManager {
            next_id: 0,
            held: HashSet::new(),
            log: Vec::new(),
            completed: Vec::new(),
        };
        let mut cascade = Cascade::new(store.layout());
        for _ in 0..4 {
            cascade.pump(&mut store, &mut mgr);
            for (id, outcome) in mgr.completed.drain(..) {
                assert!(cascade.ended(&mut store, id, &outcome));
            }
            store.poll(&mut Vec::new()).unwrap();
        }

        assert_eq!(
            mgr.log,
            vec![(a.key, true, None), (b.key, false, Some(a.key))],
            "cold manager must receive row-bearing root A then linked rowless leaf B"
        );
        assert!(
            !store.index().contains(&b.key),
            "retired rowless NVMe leaf B must be removed from local disk index"
        );
        assert!(
            store.index().contains(&a.key),
            "row-bearing root A must stay indexed locally after B moves"
        );
        assert!(store.held.is_empty());
        assert!(store.finishing.is_empty());
        assert!(
            log.borrow()
                .calls
                .iter()
                .any(|call| matches!(call, Call::Unlink { path, .. } if *path == b_path)),
            "production DiskStore::retired must issue Call::Unlink for retired rowless NVMe leaf B"
        );

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_pool_fork_promotion_credits_only_marginal_pages_above_profitable_ancestor() {
        use crate::store::TierStore;

        // Geometry with PAGE = 16 KiB, ROW = 64 KiB (4 * PAGE):
        // - 1 marginal page with 2 children: (2 - 1) * 16 KiB = 16 KiB <= 64 KiB -> false
        // - 101 total pages with 2 children: (2 - 1) * 101 * 16 KiB > 64 KiB -> true
        let geom = vec![rank(PAGE_TOKENS, &[("k", 8192), ("v", 8192)], 65_536)];
        let Some(dir) = test_directory("disk", "pool-fork-marginal-pages") else {
            return;
        };

        let base_toks: Vec<u32> = (0..(101 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(7))
            .collect();
        let mut h1 = PrefixHistory::new(IDENTITY);
        let mut t1 = base_toks.clone();
        t1.extend((0..PAGE_TOKENS as u32).map(|t| t + 100_000));
        h1.append(&t1, &[]).unwrap();

        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut t2 = base_toks;
        t2.extend((0..PAGE_TOKENS as u32).map(|t| t + 200_000));
        h2.append(&t2, &[]).unwrap();

        let p = endpoint_header(&geom, &h1, 100 * PAGE_TOKENS, None);
        let a = endpoint_header(&geom, &h1, 101 * PAGE_TOKENS, Some(100 * PAGE_TOKENS));
        let c1 = endpoint_header(&geom, &h1, 102 * PAGE_TOKENS, Some(101 * PAGE_TOKENS));
        let c2 = endpoint_header(&geom, &h2, 102 * PAGE_TOKENS, Some(101 * PAGE_TOKENS));

        let log = Rc::new(RefCell::new(Log::default()));
        let mut store = DiskStore::new(
            crate::testing::directory_lock(&dir).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geom.clone(),
            vec![
                scanned(&dir, p.clone(), 4, true),
                scanned(&dir, a.clone(), 3, true),
                scanned(&dir, c1.clone(), 2, true),
                scanned(&dir, c2.clone(), 1, true),
            ],
            Box::new(Recorder(log)),
        )
        .unwrap();
        // At 1 MB/s: 100 pages + 64 KiB row = 1_703_936 B -> ~1.70 s transfer.
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));
        store.index_mut().set_prefill_saved_ns(&p.key, 10_000_000_000); // 10 s -> profitable
        store.index_mut().set_prefill_saved_ns(&a.key, 1_000_000); // 1 ms -> unprofitable
        store.index_mut().set_prefill_saved_ns(&c1.key, 10_000_000_000);
        store.index_mut().set_prefill_saved_ns(&c2.key, 10_000_000_000);

        assert!(store.spill_eligible_pool(p.key));
        assert_eq!(store.index().node(&a.key).unwrap().children(), 2);
        assert!(
            !store.spill_eligible_pool(a.key),
            "fork child A with 1 marginal page above standalone-profitable P must not be promoted"
        );

        // If P itself is unprofitable with only 1 child, A has all 101 marginal pages above 0.
        store.index_mut().set_prefill_saved_ns(&p.key, 1_000_000);
        assert!(!store.spill_eligible_pool(p.key));
        assert!(
            store.spill_eligible_pool(a.key),
            "without a profitable ancestor, A's 101 marginal pages justify fork promotion"
        );

        // Giving unprofitable P a second child promotes P via fork deduplication (100 pages),
        // which reduces nested child fork A to 1 marginal page and stops double-counting P.
        let mut hp_side = PrefixHistory::new(IDENTITY);
        let mut tp_side: Vec<u32> = (0..(100 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(7))
            .collect();
        tp_side.extend((0..PAGE_TOKENS as u32).map(|t| t + 300_000));
        hp_side.append(&tp_side, &[]).unwrap();
        let p_side = endpoint_header(&geom, &hp_side, 101 * PAGE_TOKENS, Some(100 * PAGE_TOKENS));
        let p_side_path = dir.join("p_side.bin");
        store
            .index_mut()
            .insert(
                p_side.key,
                Some(p.key),
                p_side.bucket,
                p_side.tail_pages as usize,
                true,
                true,
                DiskRecord {
                    header: p_side.clone(),
                    shard_packed: crate::shared::packed::ShardPacked::default(),
                    path: p_side_path,
                    bytes: p_side.length_with_row(),
                    failed: false,
                },
            )
            .unwrap();
        store
            .index_mut()
            .set_prefill_saved_ns(&p_side.key, 10_000_000_000);
        assert_eq!(store.index().node(&p.key).unwrap().children(), 2);
        assert!(
            store.spill_eligible_pool(p.key),
            "100-page fork P with 2 children is eligible via fork deduplication"
        );
        assert!(
            !store.spill_eligible_pool(a.key),
            "nested fork A must not double-count fork-eligible ancestor P's 100 pages"
        );

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_rowless_root_does_not_cover_descendant_fork_dedup_credit() {
        use crate::store::TierStore;

        let Some(dir) = test_directory("disk", "rowless-root-coverage") else {
            return;
        };
        let geom = vec![rank(PAGE_TOKENS, &[("k", 8192), ("v", 8192)], 65_536)];

        let base_toks: Vec<u32> = (0..(101 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(19))
            .collect();
        let mut h1 = PrefixHistory::new(IDENTITY);
        let mut t1 = base_toks.clone();
        t1.extend((0..PAGE_TOKENS as u32).map(|t| t + 100_000));
        h1.append(&t1, &[]).unwrap();

        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut t2 = base_toks;
        t2.extend((0..PAGE_TOKENS as u32).map(|t| t + 200_000));
        h2.append(&t2, &[]).unwrap();

        // Rowless root P (100 pages, high prefill_saved_ns so it would be standalone-profitable
        // if it carried a row) above row-bearing fork A (101 pages, 2 children c1/c2).
        let p = endpoint_header(&geom, &h1, 100 * PAGE_TOKENS, None);
        let a = endpoint_header(&geom, &h1, 101 * PAGE_TOKENS, Some(100 * PAGE_TOKENS));
        let c1 = endpoint_header(&geom, &h1, 102 * PAGE_TOKENS, Some(101 * PAGE_TOKENS));
        let c2 = endpoint_header(&geom, &h2, 102 * PAGE_TOKENS, Some(101 * PAGE_TOKENS));

        let log = Rc::new(RefCell::new(Log::default()));
        let mut store = DiskStore::new(
            crate::testing::directory_lock(&dir).unwrap(),
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geom,
            vec![
                scanned(&dir, p.clone(), 4, false),
                scanned(&dir, a.clone(), 3, true),
                scanned(&dir, c1.clone(), 2, true),
                scanned(&dir, c2.clone(), 1, true),
            ],
            Box::new(Recorder(log)),
        )
        .unwrap();
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));
        store.index_mut().set_prefill_saved_ns(&p.key, 10_000_000_000);
        store.index_mut().set_prefill_saved_ns(&a.key, 1_000_000);
        store.index_mut().set_prefill_saved_ns(&c1.key, 10_000_000_000);
        store.index_mut().set_prefill_saved_ns(&c2.key, 10_000_000_000);

        assert!(
            !store.spill_eligible_pool(p.key),
            "rowless root P cannot start a put on a cold manager and must not be eligible"
        );
        assert!(
            store.spill_eligible_pool(a.key),
            "rowless root P must not reduce descendant fork A's 101-page deduplication credit"
        );

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn standalone_disk_admission_and_spill_use_active_inbound_rate_while_stats_keep_wall_rate() {
        let full = history(500);
        let rec_header = header(&geometry(), &full, 2 * PAGE_TOKENS, None);
        let (mut store, log) = store_with(
            vec![scanned(&directory(), rec_header.clone(), 0, true)],
            1 << 30,
        );
        let dir = store.directory().to_path_buf();

        // Restore completes after 200 ms wall time, of which 199 ms was excluded copier
        // gate/queue wait and ~1 ms was active NVMe+copy transfer.
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        let bytes = hit.bytes;
        store
            .fetch(
                hit,
                InboundTicket {
                    key: rec_header.key,
                    pages: pages(0..2),
                    slot: StateSlotId(1),
                },
            )
            .unwrap();
        let fetch_id = last_job_id(&log);
        store.inbound.get_mut(&fetch_id).unwrap().started =
            Instant::now() - Duration::from_millis(200);
        complete(
            &log,
            TransportEvent::Fetched {
                id: fetch_id,
                result: Ok(bytes),
                excluded_wait: Duration::from_millis(199),
            },
            &mut store,
        );

        // `StoreStats::inbound_rate` preserves contended wall-clock throughput for observability,
        // while `DiskStore::hit` uses `active_inbound_rate` to match uncontended prefill pricing.
        let stats = store.stats();
        let wall_seconds = bytes as f64 / stats.inbound_rate.max(1.0);
        assert!(
            !crate::worth_restore(wall_seconds, 0.100),
            "StoreStats::inbound_rate lost wall-clock wait: wall_seconds={wall_seconds}s (inbound_rate={})",
            stats.inbound_rate
        );
        let contended_hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert!(
            crate::worth_restore(contended_hit.estimated_seconds, 0.100),
            "DiskStore::hit must price with active_inbound_rate: estimated={}s (active_rate={}, wall_rate={})",
            contended_hit.estimated_seconds,
            stats.active_inbound_rate,
            stats.inbound_rate
        );

        // Standalone write-side NVMe spill profitability uses active_inbound_rate.
        let mut ids = Ids::new();
        let mut candidate = checkpoint(
            &mut ids,
            &full,
            2 * PAGE_TOKENS,
            None,
            pages(20..22),
            2,
            StateSlotId(9),
        );
        candidate.prefill_saved_ns = 100_000_000;
        assert!(
            store.spill_eligible_nvme_with_rates(&candidate, true, None).0,
            "standalone DiskStore spill must use active_inbound_rate ({}) rather than contended wall rate ({})",
            store.active_inbound_rate.get(),
            store.stats().inbound_rate
        );

        // Genuine slow NVMe (zero excluded_wait) still degrades active_inbound_rate and rejects
        // both online restores and spills.
        for seq in 0..3u32 {
            let h = store.lookup(&full, 0, u64::MAX).unwrap();
            let b = h.bytes;
            store
                .fetch(
                    h,
                    InboundTicket {
                        key: rec_header.key,
                        pages: pages(10 + seq * 2..12 + seq * 2),
                        slot: StateSlotId(2 + seq),
                    },
                )
                .unwrap();
            let id = last_job_id(&log);
            store.inbound.get_mut(&id).unwrap().started =
                Instant::now() - Duration::from_millis(200);
            complete(
                &log,
                TransportEvent::Fetched {
                    id,
                    result: Ok(b),
                    excluded_wait: Duration::ZERO,
                },
                &mut store,
            );
        }
        let slow_hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert!(
            !crate::worth_restore(slow_hit.estimated_seconds, 0.100),
            "genuine slow NVMe must reject online restores: estimated={}s (active_rate={})",
            slow_hit.estimated_seconds,
            store.active_inbound_rate.get()
        );
        assert!(
            !store.spill_eligible_nvme_with_rates(&candidate, true, None).0,
            "genuine slow NVMe must degrade active_inbound_rate ({}) and skip unprofitable spills",
            store.active_inbound_rate.get()
        );

        drop(store);
        let _ = fs::remove_dir_all(dir);
    }
}
