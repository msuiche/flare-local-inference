/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Non-blocking per-rank CUDA copy-stream worker for two-tier VMM KV page migration.
//!
//! Each rank that executes KV page migration owns one dedicated low-priority CUDA stream and
//! completion event on a background thread (`flare-kv-mig`). Copies are sliced into bounded
//! quanta (`KV_MIGRATION_QUANTUM_BYTES`, 8 MiB) so that single-host PCIe multi-rank deployments
//! coordinate through `CopyEngineGate` (`OffloadPriority::Urgent` for promotion,
//! `OffloadPriority::Background` for proactive low-watermark demotion) without deadlocking
//! against in-graph peer copies or draining the model execution stream.

use std::{
    collections::HashSet,
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread::{self, JoinHandle},
};

use flare_selene::CacheGeometry;

use crate::{
    Error, ExecutionError, Result,
    cache::PageId,
    cuda::{BATCH_ENTRIES, Event, Stream},
    execution::SharedHostKvBacking,
    offload::{CopyEngineGate, OffloadPriority},
};

/// Maximum payload bytes packed into one `CopyEngineGate` KV migration copy quantum (8 MiB).
pub const KV_MIGRATION_QUANTUM_BYTES: usize = 8 << 20;

/// Result of submitting a KV page migration batch to an executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvMigrationStart {
    /// Asynchronous GPU copy is in flight; poll `poll_kv_migration` for completion.
    Pending,
    /// Copy completed synchronously or required zero bytes on this rank (for example, when a
    /// peer rank elided redundant D2H copies targeting shared physical host-VMM backing).
    Completed,
}

/// Completion status of an asynchronous KV page migration batch.
#[derive(Clone, Debug)]
pub(crate) struct KvMigrationOutcome {
    pub result: Result<()>,
    /// True when the CUDA copy stream confirmed drain, making destination pages safe to return
    /// to `free_pages` on rollback.
    pub drained: bool,
}

impl KvMigrationOutcome {
    pub(crate) fn ok() -> Self {
        Self {
            result: Ok(()),
            drained: true,
        }
    }

    pub(crate) fn err(error: Error, drained: bool) -> Self {
        Self {
            result: Err(error),
            drained,
        }
    }
}

/// One bounded batch of `(destination, source, size)` device-address copy descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KvMigrationQuantum {
    pub dsts: Vec<u64>,
    pub srcs: Vec<u64>,
    pub sizes: Vec<usize>,
    pub bytes: usize,
}

/// Validate `(source, destination)` page pairs against `cache` and expand them into bounded
/// copy quanta of at most `quantum_bytes` bytes and `BATCH_ENTRIES` descriptors.
///
/// On peer local ranks sharing physical host-VMM backing for replicated KV planes
/// (`shared_host_kv.is_writer_rank == false`), writes whose destination byte range lies inside a
/// shared host-VMM range are elided because rank 0 writes the identical bytes to the same
/// physical host RAM.
pub(crate) fn expand_kv_migration_quanta(
    cache: &CacheGeometry,
    shared_host_kv: Option<&SharedHostKvBacking>,
    pairs: &[(PageId, PageId)],
    quantum_bytes: usize,
) -> Result<Vec<KvMigrationQuantum>> {
    if shared_host_kv.is_some_and(|shared| shared.shared_byte_ranges.len() != cache.planes.len()) {
        return Err(Error::execution(
            ExecutionError::Manifest,
            "shared host KV plane count differs from cache geometry",
        ));
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let quantum_limit = quantum_bytes.max(1).min(crate::cuda::BATCH_BYTES);
    let mut destinations = HashSet::with_capacity(pairs.len());
    for &(src, dst) in pairs {
        if u64::from(src.0) >= cache.page_capacity || u64::from(dst.0) >= cache.page_capacity {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration index out of range",
            ));
        }
        if src == dst {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration source and destination must differ",
            ));
        }
        if !destinations.insert(dst) {
            return Err(Error::execution(
                ExecutionError::State,
                "duplicate destination page in KV migration batch",
            ));
        }
    }

    let mut quanta = Vec::new();
    let mut dsts = Vec::new();
    let mut srcs = Vec::new();
    let mut sizes = Vec::new();
    let mut bytes = 0usize;

    let flush = |quanta: &mut Vec<KvMigrationQuantum>,
                 dsts: &mut Vec<u64>,
                 srcs: &mut Vec<u64>,
                 sizes: &mut Vec<usize>,
                 bytes: &mut usize| {
        if sizes.is_empty() {
            return;
        }
        quanta.push(KvMigrationQuantum {
            dsts: std::mem::take(dsts),
            srcs: std::mem::take(srcs),
            sizes: std::mem::take(sizes),
            bytes: *bytes,
        });
        *bytes = 0;
    };

    for (plane_idx, plane) in cache.planes.iter().enumerate() {
        let unit = usize::try_from(plane.unit_bytes).map_err(|_| {
            Error::execution(ExecutionError::Manifest, "KV plane unit size exceeds usize")
        })?;
        if unit == 0 {
            continue;
        }
        // Every page index is below capacity, so this bounds both ends of every copy.
        plane
            .unit_bytes
            .checked_mul(cache.page_capacity)
            .and_then(|bytes| plane.address.checked_add(bytes))
            .ok_or_else(|| Error::execution(ExecutionError::Manifest, "KV plane range overflow"))?;
        for &(src, dst) in pairs {
            let src_page_off = u64::from(src.0) * plane.unit_bytes;
            let dst_page_off = u64::from(dst.0) * plane.unit_bytes;
            let mut emit = |sub_dst_base: u64, sub_len_u64: u64| -> Result<()> {
                let rel_start = sub_dst_base - dst_page_off;
                let sub_len = usize::try_from(sub_len_u64).map_err(|_| {
                    Error::execution(
                        ExecutionError::Manifest,
                        "KV migration sub-range exceeds usize",
                    )
                })?;
                let mut offset = 0usize;
                while offset < sub_len {
                    let len = (sub_len - offset).min(quantum_limit);
                    let dst_off = sub_dst_base + offset as u64;
                    let src_off = src_page_off + rel_start + offset as u64;
                    if !sizes.is_empty()
                        && (sizes.len() >= BATCH_ENTRIES || bytes + len > quantum_limit)
                    {
                        flush(&mut quanta, &mut dsts, &mut srcs, &mut sizes, &mut bytes);
                    }
                    dsts.push(plane.address + dst_off);
                    srcs.push(plane.address + src_off);
                    sizes.push(len);
                    bytes += len;
                    offset += len;
                }
                Ok(())
            };
            // Only peer ranks clip writes around shared host ranges; every other rank copies
            // the whole page unit.
            match shared_host_kv {
                Some(shared) if !shared.is_writer_rank => {
                    for (sub_dst_base, sub_len) in
                        shared.writable_subranges(plane_idx, dst_page_off, plane.unit_bytes)?
                    {
                        emit(sub_dst_base, sub_len)?;
                    }
                }
                _ => emit(dst_page_off, unit as u64)?,
            }
        }
    }
    flush(&mut quanta, &mut dsts, &mut srcs, &mut sizes, &mut bytes);
    Ok(quanta)
}

struct WorkerJob {
    quanta: Vec<KvMigrationQuantum>,
    priority: OffloadPriority,
}

/// Dedicated per-rank asynchronous KV migration thread owning one low-priority CUDA stream.
pub(crate) struct KvMigrationWorker {
    sender: Option<Sender<WorkerJob>>,
    receiver: Receiver<KvMigrationOutcome>,
    thread: Option<JoinHandle<bool>>,
    in_flight: bool,
}

impl KvMigrationWorker {
    /// Spawn a background worker bound to `(context, device)` with an optional `CopyEngineGate`.
    pub(crate) fn spawn(
        context: usize,
        device: i32,
        copy_gate: Option<Arc<CopyEngineGate>>,
    ) -> Result<Self> {
        let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
        let (done_tx, done_rx) = mpsc::channel::<KvMigrationOutcome>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<()>>(1);
        let thread = thread::Builder::new()
            .name(format!("flare-kv-mig-{device}"))
            .spawn(move || run_worker(context, device, copy_gate, job_rx, done_tx, init_tx))
            .map_err(|error| {
                Error::execution(
                    ExecutionError::Worker,
                    format!("cannot start KV migration worker thread: {error}"),
                )
            })?;
        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender: Some(job_tx),
                receiver: done_rx,
                thread: Some(thread),
                in_flight: false,
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = thread.join();
                Err(Error::execution(
                    ExecutionError::Worker,
                    "KV migration worker exited before initializing CUDA stream",
                ))
            }
        }
    }

    pub(crate) fn in_flight(&self) -> bool {
        self.in_flight
    }

    /// Submit `quanta` at `priority` non-blockingly. Rejects overlapping submissions while a
    /// previous migration job is still in flight.
    pub(crate) fn start(
        &mut self,
        quanta: Vec<KvMigrationQuantum>,
        priority: OffloadPriority,
    ) -> Result<KvMigrationStart> {
        if self.in_flight {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration is already in flight on this rank",
            ));
        }
        if quanta.is_empty() {
            return Ok(KvMigrationStart::Completed);
        }
        let sender = self.sender.as_ref().ok_or_else(|| {
            Error::execution(ExecutionError::Closed, "KV migration worker is closed")
        })?;
        sender
            .send(WorkerJob { quanta, priority })
            .map_err(|_| {
                Error::execution(
                    ExecutionError::Worker,
                    "KV migration worker thread terminated unexpectedly",
                )
            })?;
        self.in_flight = true;
        Ok(KvMigrationStart::Pending)
    }

    /// Poll non-blockingly for completion of the active KV migration job.
    pub(crate) fn poll(&mut self) -> Result<Option<KvMigrationOutcome>> {
        if !self.in_flight {
            return Ok(None);
        }
        match self.receiver.try_recv() {
            Ok(outcome) => {
                self.in_flight = false;
                Ok(Some(outcome))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                self.in_flight = false;
                Err(Error::execution(
                    ExecutionError::Worker,
                    "KV migration worker thread disconnected while migration was in flight",
                ))
            }
        }
    }

    /// Block until the active KV migration job finishes, if any.
    pub(crate) fn wait(&mut self) -> Result<KvMigrationOutcome> {
        if !self.in_flight {
            return Ok(KvMigrationOutcome::ok());
        }
        match self.receiver.recv() {
            Ok(outcome) => {
                self.in_flight = false;
                Ok(outcome)
            }
            Err(_) => {
                self.in_flight = false;
                Err(Error::execution(
                    ExecutionError::Worker,
                    "KV migration worker thread disconnected while waiting for completion",
                ))
            }
        }
    }

    /// Drain any in-flight migration and join the background worker thread, returning `Ok(())`
    /// only when the CUDA copy stream confirmed drain without error.
    pub(crate) fn close(&mut self) -> Result<()> {
        let mut drained = true;
        let mut first_error: Option<Error> = None;
        if self.in_flight {
            match self.wait() {
                Ok(outcome) => {
                    drained &= outcome.drained;
                    if let Err(err) = outcome.result {
                        first_error.get_or_insert(err);
                    }
                }
                Err(err) => {
                    drained = false;
                    first_error.get_or_insert(err);
                }
            }
        }
        drop(self.sender.take());
        if let Some(handle) = self.thread.take() {
            match handle.join() {
                Ok(worker_drained) => drained &= worker_drained,
                Err(_) => {
                    drained = false;
                    first_error.get_or_insert_with(|| {
                        Error::execution(
                            ExecutionError::Worker,
                            "KV migration worker thread panicked during shutdown",
                        )
                    });
                }
            }
        }
        if !drained {
            return Err(first_error.unwrap_or_else(|| {
                Error::drain(Error::execution(
                    ExecutionError::Worker,
                    "KV migration copy stream did not confirm drain during shutdown",
                ))
            }));
        }
        if let Some(err) = first_error {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for KvMigrationWorker {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn drain_copy_stream(stream: &Stream, event: &Event) -> bool {
    if stream.record(event).is_ok() && event.synchronize().is_ok() {
        return true;
    }
    stream.synchronize().is_ok()
}

fn execute_quanta(
    stream: &Stream,
    event: &Event,
    copy_gate: Option<&CopyEngineGate>,
    quanta: &[KvMigrationQuantum],
    priority: OffloadPriority,
) -> KvMigrationOutcome {
    if quanta.is_empty() {
        return KvMigrationOutcome::ok();
    }
    if let Some(gate) = copy_gate {
        for quantum in quanta {
            let lease = match gate.enter_offload_batch(priority) {
                Ok(lease) => lease,
                Err(error) => {
                    return KvMigrationOutcome::err(error, true);
                }
            };
            let step = (|| -> Result<()> {
                // SAFETY: Every quantum descriptor was validated against fixed VMM KV_PAGES
                // bounds and the scheduler pinned source checkpoints and reserved disjoint
                // unaliased destination pages whose write fence already completed.
                unsafe {
                    stream.copy_batch(&quantum.dsts, &quantum.srcs, &quantum.sizes)?;
                }
                stream.record(event)?;
                event.synchronize()?;
                Ok(())
            })();
            if let Err(error) = step {
                let drained = drain_copy_stream(stream, event);
                if !drained {
                    // Terminally poison the shared Copy Engine gate BEFORE releasing the offload
                    // lease so no peer-copy graph can launch while undrained DMA may still run.
                    gate.poison(format!(
                        "asynchronous KV migration copy stream failed to drain after error: {error}"
                    ));
                }
                drop(lease);
                return KvMigrationOutcome::err(error, drained);
            }
            drop(lease);
        }
        KvMigrationOutcome::ok()
    } else {
        let step = (|| -> Result<()> {
            for quantum in quanta {
                // SAFETY: Every quantum descriptor was validated against fixed VMM KV_PAGES
                // bounds and source/destination pages are quiescent and disjoint.
                unsafe {
                    stream.copy_batch(&quantum.dsts, &quantum.srcs, &quantum.sizes)?;
                }
            }
            stream.record(event)?;
            event.synchronize()?;
            Ok(())
        })();
        match step {
            Ok(()) => KvMigrationOutcome::ok(),
            Err(error) => {
                let drained = drain_copy_stream(stream, event);
                KvMigrationOutcome::err(error, drained)
            }
        }
    }
}

fn run_worker(
    context: usize,
    device: i32,
    copy_gate: Option<Arc<CopyEngineGate>>,
    jobs: Receiver<WorkerJob>,
    replies: Sender<KvMigrationOutcome>,
    init: mpsc::SyncSender<Result<()>>,
) -> bool {
    let stream = match Stream::open_lowest_priority(context, device) {
        Ok(stream) => stream,
        Err(error) => {
            let _ = init.send(Err(error));
            return true;
        }
    };
    // A blocking event sleeps this thread while `synchronize` waits for a copy batch instead
    // of occupying a core on every rank.
    let event = match stream.blocking_event() {
        Ok(event) => event,
        Err(error) => {
            let _ = init.send(Err(error));
            return true;
        }
    };
    let _ = init.send(Ok(()));
    let mut clean = true;
    while let Ok(job) = jobs.recv() {
        let outcome = execute_quanta(
            &stream,
            &event,
            copy_gate.as_deref(),
            &job.quanta,
            job.priority,
        );
        clean &= outcome.drained;
        if replies.send(outcome).is_err() {
            break;
        }
    }
    clean &= drain_copy_stream(&stream, &event);
    clean
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_selene::geometry::Plane;

    fn test_geometry(pages: u64, planes: &[(&str, u64, u64)]) -> CacheGeometry {
        CacheGeometry {
            page_tokens: 128,
            page_capacity: pages,
            row_capacity: 4,
            row: Plane {
                name: "state".into(),
                address: 0x1000_0000,
                unit_bytes: 4096,
            },
            planes: planes
                .iter()
                .map(|&(name, addr, unit)| Plane {
                    name: name.into(),
                    address: addr,
                    unit_bytes: unit,
                })
                .collect(),
            snapshot_pages: Vec::new(),
            codec_fields: Vec::new(),
            placement: Default::default(),
        }
    }

    #[test]
    fn quanta_slice_to_8mib_and_elide_peer_shared_host_d2h_writes() {
        // 2 MiB per page across 2 planes (1 MiB each): 12 pages = 24 MiB -> 3 quanta of 8 MiB.
        let geom = test_geometry(
            64,
            &[("k", 0x2000_0000, 1 << 20), ("v", 0x4000_0000, 1 << 20)],
        );
        let pairs: Vec<(PageId, PageId)> = (0..12)
            .map(|i| (PageId(i), PageId(32 + i)))
            .collect();

        // Rank 0 (writer) executes every descriptor in 8 MiB quanta.
        let writer_shared = SharedHostKvBacking {
            is_writer_rank: true,
            shared_byte_ranges: vec![
                vec![(32 << 20)..(64 << 20)],
                vec![(32 << 20)..(64 << 20)],
            ],
        };
        let r0 = expand_kv_migration_quanta(
            &geom,
            Some(&writer_shared),
            &pairs,
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert_eq!(r0.len(), 3);
        assert!(r0.iter().all(|q| q.bytes == KV_MIGRATION_QUANTUM_BYTES));

        // Peer rank elides 100% of D2H writes into shared host byte ranges.
        let peer_shared = SharedHostKvBacking {
            is_writer_rank: false,
            shared_byte_ranges: writer_shared.shared_byte_ranges.clone(),
        };
        let peer_d2h = expand_kv_migration_quanta(
            &geom,
            Some(&peer_shared),
            &pairs,
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert!(
            peer_d2h.is_empty(),
            "peer rank must elide redundant D2H copies into shared host ranges"
        );

        // Peer rank executes 100% of H2D promotions (shared host src -> local device dst).
        let promote_pairs: Vec<(PageId, PageId)> = (0..12)
            .map(|i| (PageId(32 + i), PageId(i)))
            .collect();
        let peer_h2d = expand_kv_migration_quanta(
            &geom,
            Some(&peer_shared),
            &promote_pairs,
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert_eq!(peer_h2d.len(), 3);
        assert_eq!(peer_h2d.iter().map(|q| q.bytes).sum::<usize>(), 24 << 20);
    }

    #[test]
    fn mixed_replicated_and_sharded_planes_elide_only_replicated_host_writes() {
        let geom = test_geometry(
            64,
            &[
                ("mla_latent", 0x2000_0000, 1 << 20),
                ("sharded_gqa", 0x4000_0000, 1 << 20),
            ],
        );
        let peer_shared = SharedHostKvBacking {
            is_writer_rank: false,
            shared_byte_ranges: vec![vec![(32 << 20)..(64 << 20)], Vec::new()],
        };
        let pairs = vec![(PageId(0), PageId(32)), (PageId(1), PageId(33))];
        let peer = expand_kv_migration_quanta(
            &geom,
            Some(&peer_shared),
            &pairs,
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert_eq!(peer.len(), 1);
        assert_eq!(peer[0].bytes, 2 << 20);
        assert!(peer[0].dsts.iter().all(|&addr| addr >= 0x4000_0000));
    }

    #[test]
    fn quanta_reject_out_of_range_self_copy_and_duplicate_destinations() {
        let geom = test_geometry(16, &[("k", 0x2000_0000, 4096)]);
        assert!(expand_kv_migration_quanta(&geom, None, &[(PageId(0), PageId(16))], 8 << 20).is_err());
        assert!(expand_kv_migration_quanta(&geom, None, &[(PageId(2), PageId(2))], 8 << 20).is_err());
        assert!(
            expand_kv_migration_quanta(
                &geom,
                None,
                &[(PageId(0), PageId(8)), (PageId(1), PageId(8))],
                8 << 20,
            )
            .is_err()
        );
    }

    #[test]
    fn shared_host_ranges_require_one_entry_per_cache_plane() {
        let cache = test_geometry(2, &[("kv", 0x2000_0000, 4096)]);
        let pairs = [(PageId(0), PageId(1))];
        for is_writer_rank in [false, true] {
            let mut shared = SharedHostKvBacking {
                is_writer_rank,
                shared_byte_ranges: vec![Vec::new()],
            };
            assert_eq!(shared.writable_subranges(0, 0, 4096).unwrap(), [(0, 4096)]);
            for len in [0, 4096] {
                assert!(matches!(
                    shared.writable_subranges(1, 0, len),
                    Err(Error::Execution(ExecutionError::Manifest(_)))
                ));
            }
            for count in [0, 2] {
                shared.shared_byte_ranges.resize_with(count, Vec::new);
                assert!(matches!(
                    expand_kv_migration_quanta(
                        &cache,
                        Some(&shared),
                        &pairs,
                        KV_MIGRATION_QUANTUM_BYTES,
                    ),
                    Err(Error::Execution(ExecutionError::Manifest(_)))
                ));
            }
        }
    }

    #[test]
    fn overflowing_ranges_are_not_treated_as_read_only_pages() {
        let peer = SharedHostKvBacking {
            is_writer_rank: false,
            shared_byte_ranges: vec![vec![0..u64::MAX]],
        };
        assert!(
            peer.writable_subranges(0, u64::MAX - 1, 1)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            peer.writable_subranges(0, u64::MAX - 1, 2),
            Err(Error::Execution(ExecutionError::Manifest(_)))
        ));
        let pairs = [(PageId(0), PageId(1))];
        for (address, unit) in [(0, 1 << 63), (u64::MAX - 7, 4)] {
            let cache = test_geometry(2, &[("kv", address, unit)]);
            assert!(matches!(
                expand_kv_migration_quanta(&cache, Some(&peer), &pairs, KV_MIGRATION_QUANTUM_BYTES),
                Err(Error::Execution(ExecutionError::Manifest(_)))
            ));
        }
    }

    #[test]
    fn expand_quanta_clips_partial_overlap_against_read_only_peer_host_ranges() {
        let cache = test_geometry(8, &[("kv", 0x2000_0000, 3 << 20)]);
        // Read-only shared host backing starts at 4 MiB (inside page 1: [3 MiB, 6 MiB))
        // and ends at 8 MiB (inside page 2: [6 MiB, 9 MiB)).
        let peer_shared = SharedHostKvBacking {
            is_writer_rank: false,
            shared_byte_ranges: vec![vec![(4 << 20)..(8 << 20)]],
        };
        // Demoting page 0 -> page 1: [3 MiB, 4 MiB) is writable, [4 MiB, 6 MiB) MUST be elided!
        let q1 = expand_kv_migration_quanta(
            &cache,
            Some(&peer_shared),
            &[(PageId(0), PageId(1))],
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert_eq!(q1.len(), 1);
        assert_eq!(q1[0].dsts, vec![0x2000_0000 + (3 << 20)]);
        assert_eq!(q1[0].srcs, vec![0x2000_0000]);
        assert_eq!(q1[0].sizes, vec![1 << 20]);

        // Demoting page 0 -> page 2: [6 MiB, 8 MiB) MUST be elided, [8 MiB, 9 MiB) stays writable
        // copying from matching source offset (+2 MiB inside page 0).
        let q2 = expand_kv_migration_quanta(
            &cache,
            Some(&peer_shared),
            &[(PageId(0), PageId(2))],
            KV_MIGRATION_QUANTUM_BYTES,
        )
        .unwrap();
        assert_eq!(q2.len(), 1);
        assert_eq!(q2[0].dsts, vec![0x2000_0000 + (8 << 20)]);
        assert_eq!(q2[0].srcs, vec![0x2000_0000 + (2 << 20)]);
        assert_eq!(q2[0].sizes, vec![1 << 20]);
    }
}
