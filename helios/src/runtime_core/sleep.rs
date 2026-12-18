/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Zero-recapture CUDA VMM GPU sleep and wake across fixed virtual addresses.

use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    ptr::null_mut,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use super::{
    NativeResources,
    cache_memory::{ChunkTier, SharedCachePlan},
    driver::{
        AllocationProperties, CU_STREAM_NON_BLOCKING, CUDA_ERROR_NOT_READY, Driver, Handle,
        Location, TensorMap,
    },
    format::{Memory, RelocationKind, invalid},
    memory::MemorySnapshot,
    payload::{self, DeviceLoadPlan},
    peer_access::{flag_mappings, grant_mappings_with_flags},
    persistent_worker::PersistentWorkerRuntime,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    async_transfer::{
        AsyncTransferRuntime, validate_channel_health, validate_channel_health_paused,
    },
    execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome},
};

/// Aggregate maximum time wake-time startup tuning graphs on one rank may run (covers large NVMe
/// pool pre-warm while staying below the 600 s multi-rank peer wake timeout).
const WAKE_TUNING_TIMEOUT: Duration = Duration::from_secs(540);
/// Bounded drain grace period after a failed or timed-out wake tuning graph before leaking handles.
const WAKE_TUNING_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const WAKE_TUNING_POLL_INTERVAL: Duration = Duration::from_micros(50);

/// Retained startup tuning graph executable and status buffer for post-wake pool re-initialization.
#[derive(Clone, Debug)]
pub(super) struct WakeTuningGraph {
    pub(super) name: String,
    pub(super) executable: Handle,
    pub(super) status_address: u64,
}

// SAFETY: `executable` is owned by `NativeResources` for the serving lifetime; direct callers of
// `NativeModel::sleep_controller()` must drain active sleep/wake transitions before dropping
// `NativeModel` (matching `context` and `execution_context`), and `destroy_execution_resources`
// poisons `RankVmmState` and clears `wake_tuning_graphs` under its mutex before destroying
// executables. Every CUDA launch binds `execution_context` under `RankVmmState`'s mutex.
unsafe impl Send for WakeTuningGraph {}

/// A device-allocation relocation whose target address is fixed for the life of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedDeviceRelocation {
    pub(super) destination_address: u64,
    pub(super) target_address: u64,
    pub(super) kind: RelocationKind,
}

/// Retained local-core reload metadata for level-2 VMM wake without re-opening or re-verifying.
pub(super) struct DeviceReloadPlan {
    pub(super) source_path: PathBuf,
    pub(super) device_plan: DeviceLoadPlan,
    pub(super) relocations: Vec<ResolvedDeviceRelocation>,
    pub(super) capacity_target: Option<(u64, [u64; 2])>,
    pub(super) tuning_output_spans: Vec<(u64, usize)>,
}

/// One fixed VMM `Memory::Device` allocation (weights, scratch, `DEVICE_POOL`, or RoCE counters).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FixedVmmAllocation {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) nbytes: usize,
    /// Kept physically mapped across sleep (for example, RoCE collective sequence counters).
    pub(super) pinned: bool,
    /// Copied to host RAM on level-1 sleep and restored verbatim on level-1 wake.
    pub(super) preserve_in_level1: bool,
    /// Zeroed on level-2 wake before payload reload (matches initial `allocate_device` zeroing).
    pub(super) zero_on_level2_wake: bool,
}

/// Per-rank CUDA VMM backing state shared between `NativeResources` teardown and `SleepController`.
pub(super) struct RankVmmState {
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    device: i32,
    rank: usize,
    integrated: bool,
    multi_host: bool,
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    persistent_worker: Option<Arc<PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<AsyncTransferRuntime>>,
    wake_tuning_graphs: Vec<WakeTuningGraph>,
    has_non_vmm_device_allocations: bool,
    fixed_allocations: Vec<FixedVmmAllocation>,
    shared_cache: Option<SharedCachePlan>,
    allocation_bases: HashMap<String, u64>,
    reload_plan: Option<DeviceReloadPlan>,
    /// Authoritative set of currently mapped VMM `(address, nbytes)` ranges per allocation name.
    active_mappings: HashMap<String, Vec<(u64, usize)>>,
    sleeping_level: Option<SleepLevel>,
    poisoned: bool,
    undrained_wake_work: bool,
    reclaimed_bytes: u64,
    kept_mapped_bytes: u64,
    host_backup_bytes: u64,
    host_backups: Vec<(u64, Vec<u8>)>,
    tuning_backups: Vec<(u64, Vec<u8>)>,
}

// SAFETY: Every CUDA operation binds `self.context` or `self.execution_context`, and all state
// mutations are serialized by the enclosing `Mutex<RankVmmState>`.
unsafe impl Send for RankVmmState {}

impl RankVmmState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_rank(
        rank: &NativeResources,
        multi_host: bool,
        pinned_allocations: &HashSet<String>,
        payload_backed_allocations: &HashSet<String>,
        zero_on_level2_allocations: &HashSet<String>,
        wake_tuning_graphs: Vec<WakeTuningGraph>,
        reload_plan: Option<DeviceReloadPlan>,
    ) -> Self {
        let shared_names: HashSet<&str> = rank
            .shared_cache_plan
            .as_ref()
            .map(|plan| plan.allocation_names.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let mut has_non_vmm_device_allocations = false;
        let mut fixed_allocations = Vec::new();
        let mut allocation_bases = HashMap::new();
        let mut active_mappings = HashMap::new();
        for (name, storage) in &rank.allocations {
            if !matches!(storage.memory, Memory::Device) || storage.nbytes == 0 {
                continue;
            }
            if !storage.fixed {
                has_non_vmm_device_allocations = true;
                continue;
            }
            allocation_bases.insert(name.clone(), storage.address);
            active_mappings.insert(name.clone(), storage.mappings.clone());
            if shared_names.contains(name.as_str()) {
                continue;
            }
            let pinned = pinned_allocations.contains(name);
            let preserve_in_level1 = !pinned && payload_backed_allocations.contains(name);
            let zero_on_level2_wake = !pinned && zero_on_level2_allocations.contains(name);
            fixed_allocations.push(FixedVmmAllocation {
                name: name.clone(),
                address: storage.address,
                nbytes: storage.nbytes,
                pinned,
                preserve_in_level1,
                zero_on_level2_wake,
            });
        }
        fixed_allocations.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            driver: Arc::clone(&rank.driver),
            context: rank.context,
            execution_context: rank.execution_context(),
            device: rank.device,
            rank: rank.rank,
            integrated: rank.integrated,
            multi_host,
            peer_readers: rank.peer_readers.clone(),
            persistent_worker: rank.persistent_worker.clone(),
            async_transfers: rank.async_transfers.clone(),
            wake_tuning_graphs,
            has_non_vmm_device_allocations,
            fixed_allocations,
            shared_cache: rank.shared_cache_plan.clone(),
            allocation_bases,
            reload_plan,
            active_mappings,
            sleeping_level: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            tuning_backups: Vec::new(),
        }
    }

    pub(super) fn has_undrained_wake_work(&self) -> bool {
        self.undrained_wake_work
    }

    /// Poison sleep state, drop retained executable handles and host backups, and take every
    /// currently mapped VMM range during `NativeResources` teardown.
    pub(super) fn take_teardown_mappings(&mut self) -> Vec<(u64, usize)> {
        self.poisoned = true;
        self.wake_tuning_graphs.clear();
        self.host_backups.clear();
        self.tuning_backups.clear();
        let mut remaining = Vec::new();
        for (_, mappings) in self.active_mappings.drain() {
            remaining.extend(mappings);
        }
        remaining
    }

    fn validate_sleepable(&self, level: SleepLevel) -> Result<()> {
        let has_unhealthy_async_transfers = self.async_transfers.iter().any(|channel| {
            validate_channel_health_paused(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )
            .is_err()
        });
        validate_sleepable_state(SleepValidationInput {
            poisoned: self.poisoned,
            has_non_vmm_device_allocations: self.has_non_vmm_device_allocations,
            integrated: self.integrated,
            multi_host: self.multi_host,
            has_async_transfers: !self.async_transfers.is_empty(),
            has_wake_tuning_graphs: !self.wake_tuning_graphs.is_empty(),
            has_unhealthy_async_transfers,
            sleeping_level: self.sleeping_level,
            has_reload_plan: self.reload_plan.is_some(),
            level,
        })
    }

    fn level1_backup_bytes(&self) -> u64 {
        let spans = self
            .reload_plan
            .as_ref()
            .map_or(&[][..], |reload| reload.tuning_output_spans.as_slice());
        planned_level1_backup_bytes(&self.fixed_allocations, spans)
    }

    fn pause_workers(&self) -> Result<()> {
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.pause()?;
        }
        for channel in self.async_transfers.iter().rev() {
            channel.pause()?;
        }
        Ok(())
    }

    /// Resume workers after a pre-unmap sleep backup rollback where all device pools,
    /// completion slots, and directory tables stayed live and untouched.
    fn resume_workers(&self) -> Result<()> {
        for channel in &self.async_transfers {
            channel.start()?;
        }
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.start()?;
        }
        Ok(())
    }

    fn check_async_transfers_running(&self) -> Result<()> {
        for channel in &self.async_transfers {
            validate_channel_health(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
        Ok(())
    }

    /// Reset async-transfer rings and completions, start transfer workers, replay referenced
    /// startup tuning graphs to rebuild pool directories under one aggregate per-rank deadline,
    /// and start any persistent worker.
    fn wake_workers_and_tuning(&mut self) -> Result<()> {
        if !self.async_transfers.is_empty() {
            for channel in &self.async_transfers {
                channel.reset_control_for_wake()?;
                channel.start()?;
            }
            let deadline = Instant::now() + WAKE_TUNING_TIMEOUT;
            for idx in 0..self.wake_tuning_graphs.len() {
                let graph = self.wake_tuning_graphs[idx].clone();
                self.replay_wake_tuning_graph(&graph, deadline)?;
            }
        }
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.start()?;
        }
        Ok(())
    }

    fn replay_wake_tuning_graph(&mut self, graph: &WakeTuningGraph, deadline: Instant) -> Result<()> {
        if remaining_wake_tuning_budget(deadline, Instant::now()).is_none() {
            return Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "wake tuning graph {:?} on rank {} exceeded {} s aggregate completion deadline",
                    graph.name,
                    self.rank,
                    WAKE_TUNING_TIMEOUT.as_secs()
                ),
            ));
        }
        // SAFETY: `self.execution_context` and `graph.executable` remain owned by
        // `NativeResources` for the serving lifetime, `destroy_execution_resources` poisons
        // `RankVmmState` before destroying executables, and all VMM mappings and async-transfer
        // workers are live before this call.
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(wake_tuning)",
                (self.driver.context_set)(self.execution_context),
            )?;
            let mut stream = null_mut();
            self.driver.check(
                "cuStreamCreate(wake_tuning)",
                (self.driver.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
            )?;
            let mut completed = null_mut();
            if let Err(err) = self.driver.check(
                "cuEventCreate(wake_tuning)",
                (self.driver.event_create)(&mut completed, 0x2),
            ) {
                let _ = (self.driver.stream_destroy)(stream);
                return Err(err);
            }
            // Allocate two adjacent 4-byte pinned words: bytes 0..4 hold the `-1` reset source for
            // `cuMemcpyHtoDAsync_v2` (supporting both `Device` and `MappedHost` status buffers
            // without alignment restrictions), and bytes 4..8 receive the terminal status readback.
            let mut status_host = null_mut();
            if let Err(err) = self.driver.check(
                "cuMemHostAlloc(wake_tuning_status)",
                (self.driver.host_allocate)(&mut status_host, 8, 0),
            ) {
                let _ = (self.driver.event_destroy)(completed);
                let _ = (self.driver.stream_destroy)(stream);
                return Err(err);
            }
            let reset_ptr = status_host.cast::<i32>();
            let readback_ptr = status_host.cast::<u8>().add(4).cast::<i32>();
            std::ptr::write(reset_ptr, -1i32);
            std::ptr::write(readback_ptr, -1i32);
            let mut enqueued = false;
            let run_result = (|| -> Result<i32> {
                self.check_async_transfers_running()?;
                enqueued = true;
                self.driver.check(
                    "cuMemcpyHtoDAsync_v2(wake_tuning_status)",
                    (self.driver.upload_async)(
                        graph.status_address,
                        reset_ptr.cast(),
                        4,
                        stream,
                    ),
                )?;
                self.driver.check(
                    "cuGraphLaunch(wake_tuning)",
                    (self.driver.graph_launch)(graph.executable, stream),
                )?;
                self.driver.check(
                    "cuMemcpyDtoHAsync_v2(wake_tuning_status)",
                    (self.driver.download_async)(
                        readback_ptr.cast(),
                        graph.status_address,
                        4,
                        stream,
                    ),
                )?;
                self.driver.check(
                    "cuEventRecord(wake_tuning)",
                    (self.driver.event_record)(completed, stream),
                )?;
                loop {
                    let query = (self.driver.event_query)(completed);
                    if query == 0 {
                        break;
                    }
                    if query != CUDA_ERROR_NOT_READY {
                        self.driver.check("cuEventQuery(wake_tuning)", query)?;
                    }
                    if remaining_wake_tuning_budget(deadline, Instant::now()).is_none() {
                        return Err(Error::execution(
                            ExecutionError::Drain,
                            format!(
                                "wake tuning graph {:?} on rank {} exceeded {} s aggregate completion deadline",
                                graph.name,
                                self.rank,
                                WAKE_TUNING_TIMEOUT.as_secs()
                            ),
                        ));
                    }
                    self.check_async_transfers_running()?;
                    std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
                }
                self.check_async_transfers_running()?;
                Ok(std::ptr::read(readback_ptr))
            })();
            match run_result {
                Ok(status) => {
                    let _ = (self.driver.host_free)(status_host);
                    let _ = (self.driver.event_destroy)(completed);
                    let _ = (self.driver.stream_destroy)(stream);
                    if status != 0 {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "wake tuning graph {:?} on rank {} failed with status {status}",
                                graph.name, self.rank
                            ),
                        ));
                    }
                    Ok(())
                }
                Err(err) => {
                    // Confirm stream drain before freeing the pinned status buffers and
                    // stream/event handles; if drain is unconfirmed, retain handles and flag
                    // undrained work so teardown retains `NativeResources` until process exit.
                    let mut drained = !enqueued;
                    if enqueued && (self.driver.event_record)(completed, stream) == 0 {
                        let drain_started = Instant::now();
                        while drain_started.elapsed() <= WAKE_TUNING_DRAIN_TIMEOUT {
                            let query = (self.driver.event_query)(completed);
                            if query == 0 {
                                drained = true;
                                break;
                            }
                            if query != CUDA_ERROR_NOT_READY {
                                break;
                            }
                            std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
                        }
                    }
                    if drained {
                        let _ = (self.driver.host_free)(status_host);
                        let _ = (self.driver.event_destroy)(completed);
                        let _ = (self.driver.stream_destroy)(stream);
                    } else {
                        self.undrained_wake_work = true;
                    }
                    Err(err)
                }
            }
        }
    }

    fn sync_context(&self) -> Result<()> {
        // SAFETY: `self.context` stays alive for the lifetime of `NativeResources`.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())
        }
    }

    fn backup_before_unmap(&mut self, level: SleepLevel) -> Result<()> {
        // SAFETY: Context is synchronized and current; every backed range is live.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            if level == SleepLevel::Level1 {
                let mut backups = Vec::new();
                let mut total_backup_bytes = 0u64;
                for alloc in &self.fixed_allocations {
                    if !alloc.preserve_in_level1 || alloc.nbytes == 0 {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(alloc.nbytes)?;
                    self.driver.check(
                        "cuMemcpyDtoH_v2(sleep_backup)",
                        (self.driver.download)(
                            bytes.as_mut_ptr().cast(),
                            alloc.address,
                            alloc.nbytes,
                        ),
                    )?;
                    total_backup_bytes = total_backup_bytes.saturating_add(alloc.nbytes as u64);
                    backups.push((alloc.address, bytes));
                }
                // Only DtoH-copy tuning spans not already covered by `backups` (covered spans are
                // restored directly by `backups` on level-1 wake, or sliced out in host RAM on
                // level-1 -> level-2 downgrade).
                let mut tuning = Vec::new();
                if let Some(reload) = self.reload_plan.as_ref() {
                    for &(address, nbytes) in &reload.tuning_output_spans {
                        if nbytes == 0 || span_covered_by(&backups, address, nbytes) {
                            continue;
                        }
                        let mut bytes = allocate_host_backup(nbytes)?;
                        self.driver.check(
                            "cuMemcpyDtoH_v2(tuning_backup)",
                            (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                        )?;
                        tuning.push((address, bytes));
                    }
                }
                self.host_backups = backups;
                self.tuning_backups = tuning;
                self.host_backup_bytes = total_backup_bytes;
            } else if let Some(reload) = self.reload_plan.as_ref() {
                let mut tuning = Vec::with_capacity(reload.tuning_output_spans.len());
                for &(address, nbytes) in &reload.tuning_output_spans {
                    if nbytes == 0 {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(nbytes)?;
                    self.driver.check(
                        "cuMemcpyDtoH_v2(tuning_backup)",
                        (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                    )?;
                    tuning.push((address, bytes));
                }
                self.tuning_backups = tuning;
                self.host_backup_bytes = 0;
            }
        }
        Ok(())
    }

    fn discard_pre_unmap_backups(&mut self) {
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
    }

    fn unmap_vmm(&mut self, level: SleepLevel) -> Result<SleepOutcome> {
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut unmapped_any = false;
        // SAFETY: All streams and workers on every rank have synchronized; VAs stay reserved.
        let unmap_result = unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            for alloc in &self.fixed_allocations {
                if alloc.pinned {
                    kept_mapped_bytes = kept_mapped_bytes.saturating_add(alloc.nbytes as u64);
                    continue;
                }
                if let Some(mappings) = self.active_mappings.get_mut(&alloc.name) {
                    while let Some((address, nbytes)) = mappings.pop() {
                        self.driver.check(
                            "cuMemUnmap(sleep)",
                            (self.driver.unmap)(address, nbytes),
                        )?;
                        unmapped_any = true;
                        reclaimed_bytes = reclaimed_bytes.saturating_add(nbytes as u64);
                    }
                }
            }
            if let Some(shared) = self.shared_cache.as_ref() {
                for name in &shared.allocation_names {
                    if let Some(mappings) = self.active_mappings.get_mut(name) {
                        while let Some((address, nbytes)) = mappings.pop() {
                            self.driver.check(
                                "cuMemUnmap(sleep_cache)",
                                (self.driver.unmap)(address, nbytes),
                            )?;
                            unmapped_any = true;
                        }
                    }
                }
                for chunk in &shared.chunks {
                    if !chunk.read_only {
                        reclaimed_bytes = reclaimed_bytes.saturating_add(chunk.bytes);
                    }
                }
            }
            Ok::<(), Error>(())
        };
        if let Err(err) = unmap_result {
            if unmapped_any {
                self.poisoned = true;
            }
            return Err(err);
        }
        self.sleeping_level = Some(level);
        self.reclaimed_bytes = reclaimed_bytes;
        self.kept_mapped_bytes = kept_mapped_bytes;
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes: self.host_backup_bytes,
        })
    }

    fn prepare_downgrade_to_level2(&self) -> Result<Vec<(u64, Vec<u8>)>> {
        self.validate_sleepable(SleepLevel::Level2)?;
        // Extract any tuning output spans that lived inside `host_backups` into fresh buffers
        // without mutating `self`, so a host OOM on any rank leaves every rank untouched at L1.
        let spans = self
            .reload_plan
            .as_ref()
            .map_or(&[][..], |reload| reload.tuning_output_spans.as_slice());
        prepare_downgrade_tuning_spans(spans, &self.tuning_backups, &self.host_backups)
    }

    fn commit_downgrade_to_level2(&mut self, extracted_tuning: Vec<(u64, Vec<u8>)>) -> SleepOutcome {
        self.tuning_backups.extend(extracted_tuning);
        self.host_backups.clear();
        self.host_backup_bytes = 0;
        self.sleeping_level = Some(SleepLevel::Level2);
        SleepOutcome {
            level: SleepLevel::Level2.as_u8(),
            reclaimed_bytes: self.reclaimed_bytes,
            kept_mapped_bytes: self.kept_mapped_bytes,
            host_backup_bytes: 0,
        }
    }

    /// Grant access to the active mappings of allocation `name`. `shared_cache` is the cache plan
    /// whose shared host chunks back the allocation, or `None` for a fixed allocation, which no
    /// cache chunk maps.
    fn grant_access_for(&self, name: &str, shared_cache: Option<&SharedCachePlan>) -> Result<()> {
        let Some(&base) = self.allocation_bases.get(name) else {
            return Ok(());
        };
        let Some(mappings) = self.active_mappings.get(name) else {
            return Ok(());
        };
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&base)
            .map_or(local.as_slice(), Vec::as_slice);
        let flagged = flag_mappings(shared_cache, name, mappings);
        grant_mappings_with_flags(
            self.rank,
            name,
            &flagged,
            readers,
            |operation, address, nbytes, access| unsafe {
                self.driver.check(
                    operation,
                    (self.driver.access)(address, nbytes, access.as_ptr(), access.len()),
                )
            },
        )
    }

    /// Unmap every range recorded in `staged` and remove it from `active_mappings`, returning
    /// `Ok(())` when the rank cleanly returned to its sleeping state (or poisoning if unmap fails).
    fn unmap_staged(&mut self, staged: &[(String, u64, usize)]) -> Result<()> {
        if staged.is_empty() {
            return Ok(());
        }
        let result = unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            for (name, address, nbytes) in staged.iter().rev() {
                self.driver.check(
                    "cuMemUnmap(wake_rollback)",
                    (self.driver.unmap)(*address, *nbytes),
                )?;
                if let Some(mappings) = self.active_mappings.get_mut(name)
                    && let Some(pos) = mappings
                        .iter()
                        .rposition(|&(a, len)| a == *address && len == *nbytes)
                {
                    mappings.remove(pos);
                }
            }
            Ok::<(), Error>(())
        };
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Stage VMM remap and weight restoration without clearing host/tuning backups or
    /// `sleeping_level`. On failure, rolls back every newly mapped VA on this rank so
    /// a subsequent `POST /v1/wake_up` can retry cleanly (especially after CUDA OOM).
    fn wake_remap_and_restore_staged(
        &mut self,
        shared_host_handles: &HashMap<usize, u64>,
    ) -> Result<(WakeOutcome, Vec<(String, u64, usize)>)> {
        if self.poisoned {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        let Some(level) = self.sleeping_level else {
            return Ok((WakeOutcome { restored_bytes: 0 }, Vec::new()));
        };
        let mut restored_bytes = 0u64;
        let mut staged: Vec<(String, u64, usize)> = Vec::new();
        let properties = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        };
        // SAFETY: Reserved VAs remain valid in `self.context`; we map new physical handles,
        // release the handle immediately after `cuMemMap`, re-grant P2P permissions, and restore
        // contents before synchronizing. Any failure rolls back all newly mapped ranges.
        let result = (|| -> Result<()> {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                let fixed = self.fixed_allocations.clone();
                for alloc in &fixed {
                    if alloc.pinned || alloc.nbytes == 0 {
                        continue;
                    }
                    let mut physical = 0;
                    self.driver.check(
                        "cuMemCreate(wake)",
                        (self.driver.physical_create)(&mut physical, alloc.nbytes, &properties, 0),
                    )?;
                    let mapped = (self.driver.map)(alloc.address, alloc.nbytes, 0, physical, 0);
                    (self.driver.physical_release)(physical);
                    self.driver.check("cuMemMap(wake)", mapped)?;
                    self.active_mappings
                        .entry(alloc.name.clone())
                        .or_default()
                        .push((alloc.address, alloc.nbytes));
                    staged.push((alloc.name.clone(), alloc.address, alloc.nbytes));
                    self.grant_access_for(&alloc.name, None)?;
                    let should_zero = match level {
                        SleepLevel::Level1 => !alloc.preserve_in_level1,
                        SleepLevel::Level2 => alloc.zero_on_level2_wake,
                    };
                    if should_zero {
                        self.driver.check(
                            "cuMemsetD8_v2(wake)",
                            (self.driver.zero)(alloc.address, 0, alloc.nbytes),
                        )?;
                    }
                    restored_bytes = restored_bytes.saturating_add(alloc.nbytes as u64);
                }

                if let Some(shared) = self.shared_cache.clone() {
                    for chunk in &shared.chunks {
                        let (physical, owns_handle) = if let Some(group_id) = chunk.shared_host_group
                            && let Some(&handle) = shared_host_handles.get(&group_id)
                        {
                            (handle, false)
                        } else {
                            let chunk_properties = shared_cache_chunk_properties(
                                chunk.tier,
                                &properties,
                                shared.host_location,
                            )?;
                            let mut handle = 0;
                            self.driver.check(
                                "cuMemCreate(wake_cache)",
                                (self.driver.physical_create)(
                                    &mut handle,
                                    chunk.bytes as usize,
                                    &chunk_properties,
                                    0,
                                ),
                            )?;
                            (handle, true)
                        };
                        let map_result = (|| -> Result<()> {
                            for (name, address, length) in &chunk.mappings {
                                self.driver.check(
                                    "cuMemMap(wake_cache)",
                                    (self.driver.map)(
                                        *address,
                                        *length as usize,
                                        0,
                                        physical,
                                        0,
                                    ),
                                )?;
                                self.active_mappings
                                    .entry(name.clone())
                                    .or_default()
                                    .push((*address, *length as usize));
                                staged.push((name.clone(), *address, *length as usize));
                            }
                            Ok(())
                        })();
                        if owns_handle {
                            (self.driver.physical_release)(physical);
                        }
                        map_result?;
                        if !chunk.read_only {
                            restored_bytes = restored_bytes.saturating_add(chunk.bytes);
                        }
                    }
                    for name in &shared.allocation_names {
                        self.grant_access_for(name, Some(&shared))?;
                    }
                    for &(address, bytes) in &shared.zero_ranges {
                        self.driver.check(
                            "cuMemsetD8_v2(wake_cache)",
                            (self.driver.zero)(address, 0, bytes),
                        )?;
                    }
                }

                match level {
                    SleepLevel::Level1 => {
                        for (address, bytes) in &self.host_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_restore)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                        for (address, bytes) in &self.tuning_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                    }
                    SleepLevel::Level2 => {
                        let reload = self.reload_plan.as_ref().ok_or_else(|| {
                            invalid("level-2 wake requires retained core reload metadata")
                        })?;
                        payload::load_device_plan_direct(
                            &self.driver,
                            &reload.source_path,
                            &reload.device_plan,
                        )?;
                        for reloc in &reload.relocations {
                            apply_resolved_relocation(&self.driver, *reloc)?;
                        }
                        if let Some((address, values)) = reload.capacity_target {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_capacity)",
                                (self.driver.upload)(address, values.as_ptr().cast(), 16),
                            )?;
                        }
                        for (address, bytes) in &self.tuning_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                    }
                }
                // Zero VRAM async-transfer completion words after payload/backup restore so
                // reset channels and replayed tuning graphs observe fresh monotonic slot state.
                for channel in &self.async_transfers {
                    if let Some((address, nbytes)) = channel.device_completions_span() {
                        self.driver.check(
                            "cuMemsetD8_v2(wake_device_completions)",
                            (self.driver.zero)(address, 0, nbytes),
                        )?;
                    }
                }
                self.driver
                    .check("cuCtxSynchronize(wake)", (self.driver.context_sync)())?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            let rollback = self.unmap_staged(&staged);
            if rollback.is_ok() && is_cuda_oom(&err) {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    format!("insufficient GPU memory to wake rank {}: {err}", self.rank),
                ));
            }
            return Err(err);
        }
        Ok((WakeOutcome { restored_bytes }, staged))
    }

    fn commit_wake(&mut self) {
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
        self.sleeping_level = None;
        self.reclaimed_bytes = 0;
        self.kept_mapped_bytes = 0;
    }
}

fn shared_cache_chunk_properties(
    tier: ChunkTier,
    device_properties: &AllocationProperties,
    host_location: Option<Location>,
) -> Result<AllocationProperties> {
    let location = match tier {
        ChunkTier::Device => device_properties.location,
        ChunkTier::Host => host_location.ok_or_else(|| {
            invalid("host-tier shared cache chunk missing host VMM allocation location")
        })?,
    };
    Ok(AllocationProperties {
        kind: device_properties.kind,
        handles: device_properties.handles,
        location,
        windows: null_mut(),
        flags: device_properties.flags,
    })
}

fn remaining_wake_tuning_budget(deadline: Instant, now: Instant) -> Option<Duration> {
    deadline.checked_duration_since(now).filter(|d| !d.is_zero())
}

#[derive(Clone, Copy, Debug)]
struct SleepValidationInput {
    poisoned: bool,
    has_non_vmm_device_allocations: bool,
    integrated: bool,
    multi_host: bool,
    has_async_transfers: bool,
    has_wake_tuning_graphs: bool,
    has_unhealthy_async_transfers: bool,
    sleeping_level: Option<SleepLevel>,
    has_reload_plan: bool,
    level: SleepLevel,
}

fn validate_sleepable_state(input: SleepValidationInput) -> Result<()> {
    if input.poisoned {
        return Err(invalid(
            "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
        ));
    }
    if input.has_non_vmm_device_allocations {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep requires fixed-address CUDA VMM device allocations; non-VMM cuMemAlloc_v2 allocations are unsupported",
        ));
    }
    if input.multi_host && input.has_async_transfers {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep for cores declaring Execution.async_transfers is unsupported on multi-host distributed clusters because wake-time startup tuning replay is not yet coordinated across hosts",
        ));
    }
    if input.has_async_transfers && !input.has_wake_tuning_graphs {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep for cores declaring Execution.async_transfers requires referenced Execution.tuning_graphs to rebuild pool directories on wake",
        ));
    }
    if input.has_unhealthy_async_transfers {
        return Err(Error::execution(
            ExecutionError::Worker,
            "cannot enter GPU sleep while an Execution.async_transfers channel is faulted or stopped",
        ));
    }
    if input.integrated && input.level == SleepLevel::Level1 {
        return Err(Error::admission(
            AdmissionError::Feature,
            "level-1 GPU sleep is unsupported on unified-memory integrated GPUs because host backups share the same physical DRAM; use level-2 sleep (level=2) to release physical memory and reload from local core files on wake",
        ));
    }
    if matches!(input.sleeping_level, Some(SleepLevel::Level2))
        && input.level == SleepLevel::Level1
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "server is already sleeping at level 2; wake before sleeping at level 1",
        ));
    }
    if input.level == SleepLevel::Level2 && !input.has_reload_plan {
        return Err(Error::admission(
            AdmissionError::Feature,
            "level-2 GPU sleep requires retained local core reload metadata",
        ));
    }
    Ok(())
}

/// Exact host-RAM backup bytes required for level-1 sleep on one rank.
fn planned_level1_backup_bytes(
    fixed_allocations: &[FixedVmmAllocation],
    tuning_output_spans: &[(u64, usize)],
) -> u64 {
    let mut total = 0u64;
    for alloc in fixed_allocations {
        if alloc.preserve_in_level1 {
            total = total.saturating_add(alloc.nbytes as u64);
        }
    }
    for &(address, nbytes) in tuning_output_spans {
        if nbytes == 0 {
            continue;
        }
        let covered = fixed_allocations.iter().any(|alloc| {
            alloc.preserve_in_level1
                && address >= alloc.address
                && address
                    .checked_add(nbytes as u64)
                    .zip(alloc.address.checked_add(alloc.nbytes as u64))
                    .is_some_and(|(end, alloc_end)| end <= alloc_end)
        });
        if !covered {
            total = total.saturating_add(nbytes as u64);
        }
    }
    total
}

/// Preflight discrete-GPU level-1 host-RAM headroom before draining requests, evicting caches,
/// or faulting large backup vectors under Linux overcommit. Fails closed when host RAM cannot be
/// queried and nonzero backup bytes are required.
fn validate_level1_host_headroom(
    required_backup_bytes: u64,
    host_ram: Option<MemorySnapshot>,
) -> Result<()> {
    if required_backup_bytes == 0 {
        return Ok(());
    }
    let Some(snapshot) = host_ram else {
        let req_gib = required_backup_bytes as f64 / (1u64 << 30) as f64;
        return Err(Error::admission(
            AdmissionError::Capacity,
            format!(
                "cannot verify available host RAM for level-1 GPU sleep backup \
                 (requires {req_gib:.2} GiB plus host headroom); use level-2 sleep (level=2) instead"
            ),
        ));
    };
    let headroom = flare_selene::offload::host_service_headroom_bytes(snapshot.total);
    let needed = required_backup_bytes.saturating_add(headroom);
    if snapshot.free < needed {
        let req_gib = required_backup_bytes as f64 / (1u64 << 30) as f64;
        let avail_gib = snapshot.free as f64 / (1u64 << 30) as f64;
        let headroom_mib = headroom / (1u64 << 20);
        return Err(Error::admission(
            AdmissionError::Capacity,
            format!(
                "insufficient available host RAM for level-1 GPU sleep backup \
                 (requires {req_gib:.2} GiB plus {headroom_mib} MiB host headroom, \
                 available {avail_gib:.2} GiB); use level-2 sleep (level=2) instead"
            ),
        ));
    }
    Ok(())
}

fn validate_ranks_host_headroom(
    ranks: impl IntoIterator<Item = (Option<SleepLevel>, u64)>,
    level: SleepLevel,
    host_ram: Option<MemorySnapshot>,
) -> Result<()> {
    if level != SleepLevel::Level1 {
        return Ok(());
    }
    let mut saw_any = false;
    let mut all_sleeping_level1 = true;
    let mut total_backup_bytes = 0u64;
    for (sleeping_level, backup_bytes) in ranks {
        saw_any = true;
        if sleeping_level != Some(SleepLevel::Level1) {
            all_sleeping_level1 = false;
        }
        total_backup_bytes = total_backup_bytes.saturating_add(backup_bytes);
    }
    if saw_any && all_sleeping_level1 {
        return Ok(());
    }
    validate_level1_host_headroom(total_backup_bytes, host_ram)
}

fn validate_host_headroom_for_ranks(
    states: &[std::sync::MutexGuard<'_, RankVmmState>],
    level: SleepLevel,
) -> Result<()> {
    validate_ranks_host_headroom(
        states
            .iter()
            .map(|s| (s.sleeping_level, s.level1_backup_bytes())),
        level,
        super::memory::host_ram_bytes(),
    )
}

fn prepare_downgrade_tuning_spans(
    tuning_output_spans: &[(u64, usize)],
    existing_tuning: &[(u64, Vec<u8>)],
    host_backups: &[(u64, Vec<u8>)],
) -> Result<Vec<(u64, Vec<u8>)>> {
    let mut extracted = Vec::new();
    for &(address, nbytes) in tuning_output_spans {
        if nbytes == 0
            || existing_tuning
                .iter()
                .any(|(addr, b)| *addr == address && b.len() == nbytes)
            || extracted
                .iter()
                .any(|(addr, b): &(u64, Vec<u8>)| *addr == address && b.len() == nbytes)
        {
            continue;
        }
        if let Some(slice) = slice_from_backups(host_backups, address, nbytes) {
            let mut copy = allocate_host_backup(nbytes)?;
            copy.copy_from_slice(slice);
            extracted.push((address, copy));
        }
    }
    Ok(extracted)
}

fn aggregate_rank_sleep_status(
    ranks: impl IntoIterator<Item = (Option<SleepLevel>, u64, u64, u64)>,
) -> SleepStatus {
    let mut first_level: Option<Option<SleepLevel>> = None;
    let mut mixed = false;
    let mut any_sleeping = false;
    let mut reclaimed_bytes = 0u64;
    let mut kept_mapped_bytes = 0u64;
    let mut host_backup_bytes = 0u64;
    for (rank_level, reclaimed, kept, backup) in ranks {
        if rank_level.is_some() {
            any_sleeping = true;
        }
        match first_level {
            None => first_level = Some(rank_level),
            Some(expected) if expected != rank_level => mixed = true,
            Some(_) => {}
        }
        reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
        kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
        host_backup_bytes = host_backup_bytes.saturating_add(backup);
    }
    let (is_sleeping, level) = if mixed {
        // Fail closed when ranks disagree: never report awake and never fabricate a single level.
        (true, None)
    } else if any_sleeping {
        (true, first_level.flatten().map(SleepLevel::as_u8))
    } else {
        (false, None)
    };
    SleepStatus {
        is_sleeping,
        level,
        reclaimed_bytes,
        kept_mapped_bytes,
        host_backup_bytes,
    }
}

fn is_cuda_oom(err: &Error) -> bool {
    matches!(
        err,
        Error::Execution(ExecutionError::Driver(crate::CudaError { code: 2, .. }))
    )
}

fn span_covered_by(backups: &[(u64, Vec<u8>)], address: u64, nbytes: usize) -> bool {
    slice_from_backups(backups, address, nbytes).is_some()
}

fn slice_from_backups(backups: &[(u64, Vec<u8>)], address: u64, nbytes: usize) -> Option<&[u8]> {
    let end = address.checked_add(nbytes as u64)?;
    for (base, bytes) in backups {
        let backup_end = base.checked_add(bytes.len() as u64)?;
        if address >= *base && end <= backup_end {
            let offset = (address - *base) as usize;
            return Some(&bytes[offset..offset + nbytes]);
        }
    }
    None
}

fn allocate_host_backup(nbytes: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(nbytes).map_err(|_| {
        Error::admission(
            AdmissionError::Capacity,
            format!("cannot allocate {nbytes} host bytes for level-1 GPU sleep backup"),
        )
    })?;
    bytes.resize(nbytes, 0);
    Ok(bytes)
}

unsafe fn apply_resolved_relocation(
    driver: &Driver,
    reloc: ResolvedDeviceRelocation,
) -> Result<()> {
    let width = match reloc.kind {
        RelocationKind::Pointer => 8,
        RelocationKind::TensorMap => 128,
    };
    let mut bytes = vec![0u8; width];
    unsafe {
        driver.check(
            "cuMemcpyDtoH_v2(wake_reloc)",
            (driver.download)(bytes.as_mut_ptr().cast(), reloc.destination_address, width),
        )?;
        match reloc.kind {
            RelocationKind::Pointer => {
                bytes[..8].copy_from_slice(&reloc.target_address.to_le_bytes());
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(bytes[..128].try_into().unwrap());
                driver.check(
                    "cuTensorMapReplaceAddress(wake_reloc)",
                    (driver.tensor_map_replace)(&mut descriptor, reloc.target_address as Handle),
                )?;
                bytes[..128].copy_from_slice(&descriptor.0);
            }
        }
        driver.check(
            "cuMemcpyHtoD_v2(wake_reloc)",
            (driver.upload)(reloc.destination_address, bytes.as_ptr().cast(), width),
        )
    }
}

/// Hook for releasing and reallocating non-VMM GPU KV codec device scratch buffers inside
/// [`ModelSleepController`] while persistent workers are paused and VMM mappings are unmapped.
pub(crate) trait CodecSleepController: Send + Sync {
    fn release_device_buffers(&self) -> Result<u64>;
    fn reallocate_device_buffers(&self) -> Result<u64>;
}

impl CodecSleepController for crate::offload::GpuCodecSleepHandle {
    fn release_device_buffers(&self) -> Result<u64> {
        Self::release_device_buffers(self)
    }

    fn reallocate_device_buffers(&self) -> Result<u64> {
        Self::reallocate_device_buffers(self)
    }
}

/// Multi-rank coordinator implementing [`SleepController`] over weak references to `NativeModel`'s
/// per-rank VMM state so `DrainGuard` ownership lifetimes remain unchanged.
pub(super) struct ModelSleepController {
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    codecs: Option<Arc<dyn CodecSleepController>>,
    codec_reclaimed_bytes: AtomicU64,
    transition: Mutex<()>,
    undrained_work: AtomicBool,
}

impl ModelSleepController {
    #[cfg(test)]
    pub(super) fn new(ranks: Vec<Weak<Mutex<RankVmmState>>>) -> Arc<Self> {
        Self::new_with_codecs(ranks, None)
    }

    pub(super) fn new_with_codecs(
        ranks: Vec<Weak<Mutex<RankVmmState>>>,
        codecs: Option<Arc<dyn CodecSleepController>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            codecs,
            codec_reclaimed_bytes: AtomicU64::new(0),
            transition: Mutex::new(()),
            undrained_work: AtomicBool::new(false),
        })
    }

    fn upgrade_ranks(&self) -> Result<Vec<Arc<Mutex<RankVmmState>>>> {
        if self.ranks.is_empty() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "VMM sleep controller has no managed GPU ranks",
            ));
        }
        self.ranks
            .iter()
            .map(|weak| {
                weak.upgrade().ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Closed,
                        "prepared model resources have already been released",
                    )
                })
            })
            .collect()
    }
}

impl SleepController for ModelSleepController {
    fn validate(&self, level: SleepLevel) -> Result<()> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        for state in &states {
            state.validate_sleepable(level)?;
        }
        validate_host_headroom_for_ranks(&states, level)?;
        Ok(())
    }

    fn default_sleep_level(&self) -> SleepLevel {
        let Ok(ranks) = self.upgrade_ranks() else {
            return SleepLevel::Level1;
        };
        let integrated = ranks
            .iter()
            .any(|rank| rank.lock().unwrap_or_else(|e| e.into_inner()).integrated);
        if integrated {
            SleepLevel::Level2
        } else {
            SleepLevel::Level1
        }
    }

    fn status(&self) -> SleepStatus {
        let Ok(ranks) = self.upgrade_ranks() else {
            return SleepStatus::default();
        };
        let mut status = aggregate_rank_sleep_status(ranks.iter().map(|rank| {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            (
                state.sleeping_level,
                state.reclaimed_bytes,
                state.kept_mapped_bytes,
                state.host_backup_bytes,
            )
        }));
        if status.is_sleeping {
            status.reclaimed_bytes = status
                .reclaimed_bytes
                .saturating_add(self.codec_reclaimed_bytes.load(Ordering::Acquire));
        }
        status
    }

    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // Phase 0: Validate every rank and host-RAM headroom before pausing any worker or mutating
        // any mapping.
        for state in &states {
            state.validate_sleepable(level)?;
        }
        validate_host_headroom_for_ranks(&states, level)?;
        if states.iter().all(|s| s.sleeping_level == Some(level)) {
            let reclaimed_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.reclaimed_bytes))
                .saturating_add(self.codec_reclaimed_bytes.load(Ordering::Acquire));
            let kept_mapped_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.kept_mapped_bytes));
            let host_backup_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.host_backup_bytes));
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
        }
        // Level-1 -> Level-2 downgrade while already sleeping: prepare tuning backups across
        // every rank before committing any rank so a host OOM leaves all ranks intact at level 1.
        if level == SleepLevel::Level2
            && states
                .iter()
                .all(|s| s.sleeping_level == Some(SleepLevel::Level1))
        {
            let prepared: Vec<Vec<(u64, Vec<u8>)>> = states
                .iter()
                .map(|state| state.prepare_downgrade_to_level2())
                .collect::<Result<_>>()?;
            let mut reclaimed_bytes = self.codec_reclaimed_bytes.load(Ordering::Acquire);
            let mut kept_mapped_bytes = 0u64;
            for (state, extracted) in states.iter_mut().zip(prepared) {
                let outcome = state.commit_downgrade_to_level2(extracted);
                reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
                kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            }
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes: 0,
            });
        }
        // Guard against falling through into fresh-sleep DtoH backup / unmap if any rank is
        // already sleeping (for example, inconsistent per-rank levels).
        if states.iter().any(|s| s.sleeping_level.is_some()) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(invalid(
                "VMM sleep ranks have inconsistent sleep states before entering sleep",
            ));
        }
        // Run all CUDA context transitions on scoped worker threads so the caller's thread-local
        // CUDA context (e.g., rank 0's execution context in same-process TP) is never clobbered,
        // while also parallelizing multi-GPU synchronization, backup, and unmapping across ranks.
        // Phase 1 barrier: pause background workers and synchronize every rank BEFORE any unmap.
        if let Err(err) = run_across_ranks(&mut states, |state| {
            state.pause_workers()?;
            state.sync_context()
        }) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(err);
        }
        // Phase 2: copy host backups before unmapping any rank so host OOM rolls back cleanly.
        let backup_results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = states
                .iter_mut()
                .map(|guard| {
                    let state: &mut RankVmmState = &mut **guard;
                    scope.spawn(move || state.backup_before_unmap(level))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Error::execution(
                            ExecutionError::Worker,
                            "sleep backup thread panicked",
                        ))
                    })
                })
                .collect()
        });
        if let Some(err) = backup_results.into_iter().find_map(Result::err) {
            for state in &mut states {
                state.discard_pre_unmap_backups();
            }
            let resume_result = run_across_ranks(&mut states, |state| state.resume_workers());
            let (final_err, poison) = finalize_backup_rollback(err, resume_result);
            if poison {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(final_err);
        }
        // Phase 3: unmap unpinned VMM physical backing across all ranks.
        // Any partial failure across ranks marks every rank poisoned so the caller fails closed.
        let outcomes = match run_across_ranks_collect(&mut states, |state| state.unmap_vmm(level)) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        };
        // Phase 4: release non-VMM GPU KV codec device scratch AFTER persistent workers are paused
        // and VMM physical backing has been unmapped, so synchronous `cuMemFree_v2` can never
        // deadlock against a resident persistent worker and sleep rejections never need codec
        // rollback. Any failure here fails closed by poisoning every rank.
        let codec_freed_bytes = if let Some(codecs) = &self.codecs {
            match run_on_scoped_thread(|| codecs.release_device_buffers()) {
                Ok(bytes) => bytes,
                Err(err) => {
                    for state in &mut states {
                        state.poisoned = true;
                    }
                    return Err(match err {
                        Error::Execution(_) => err,
                        other => Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "failed to release GPU KV codec buffers after VMM unmap: {other}"
                            ),
                        ),
                    });
                }
            }
        } else {
            0
        };
        self.codec_reclaimed_bytes
            .store(codec_freed_bytes, Ordering::Release);
        let mut reclaimed_bytes = codec_freed_bytes;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        for outcome in outcomes {
            reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
            kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            host_backup_bytes = host_backup_bytes.saturating_add(outcome.host_backup_bytes);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    fn wake(&self) -> Result<WakeOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        if states.iter().any(|s| s.poisoned) {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        if states.iter().all(|s| s.sleeping_level.is_none()) {
            return Ok(WakeOutcome { restored_bytes: 0 });
        }
        // Phase 0.5: reallocate non-VMM GPU KV codec scratch and re-upload plan tables BEFORE
        // remapping VMM slabs or restarting persistent workers, so synchronous allocations/copies
        // run while persistent workers are paused and codec OOM leaves VMM and backups untouched.
        let codec_restored_bytes = if let Some(codecs) = &self.codecs {
            match run_on_scoped_thread(|| codecs.reallocate_device_buffers()) {
                Ok(bytes) => bytes,
                Err(err) => {
                    if !matches!(err, Error::Admission(_)) {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                    }
                    return Err(err);
                }
            }
        } else {
            0
        };
        // Phase 1a: allocate any cross-rank shared physical host-VMM chunks once on rank 0 on a
        // scoped thread (never clobbering the caller serving thread's CUDA context) so every
        // local rank maps the identical physical host handles during wake.
        let mut shared_host_handles: HashMap<usize, u64> = HashMap::new();
        let needs_shared_host_wake = states.first().is_some_and(|rank0| {
            rank0
                .shared_cache
                .as_ref()
                .is_some_and(|shared| shared.chunks.iter().any(|c| c.shared_host_group.is_some()))
        });
        if needs_shared_host_wake {
            let create_res: Result<HashMap<usize, u64>> = {
                let rank0 = &states[0];
                let shared = rank0.shared_cache.as_ref().unwrap();
                let driver = Arc::clone(&rank0.driver);
                let context_addr = rank0.context as usize;
                let device = rank0.device;
                run_on_scoped_thread(|| {
                    let device_props = AllocationProperties {
                        kind: 1,
                        handles: 0,
                        location: Location { kind: 1, device },
                        windows: null_mut(),
                        flags: [0; 8],
                    };
                    let mut created: HashMap<usize, u64> = HashMap::new();
                    let res = (|| -> Result<()> {
                        unsafe {
                            driver.check("cuCtxSetCurrent", (driver.context_set)(context_addr as Handle))?;
                        }
                        for chunk in &shared.chunks {
                            let Some(group_id) = chunk.shared_host_group else {
                                continue;
                            };
                            if created.contains_key(&group_id) {
                                continue;
                            }
                            let chunk_props = shared_cache_chunk_properties(
                                chunk.tier,
                                &device_props,
                                shared.host_location,
                            )?;
                            let mut handle = 0u64;
                            unsafe {
                                driver.check(
                                    "cuMemCreate(wake_shared_host_kv)",
                                    (driver.physical_create)(
                                        &mut handle,
                                        chunk.bytes as usize,
                                        &chunk_props,
                                        0,
                                    ),
                                )?;
                            }
                            created.insert(group_id, handle);
                        }
                        Ok(())
                    })();
                    if let Err(err) = res {
                        let mut release_failed = None;
                        for (_, handle) in created.drain() {
                            let rc = unsafe { (driver.physical_release)(handle) };
                            if let Err(rel_err) = driver.check("cuMemRelease(shared_host_kv)", rc) {
                                release_failed.get_or_insert(rel_err);
                            }
                        }
                        if let Some(rel_err) = release_failed {
                            return Err(invalid(format!(
                                "shared host KV wake allocation failed ({err}) and failed to release temporary host handle ({rel_err})"
                            )));
                        }
                        return Err(err);
                    }
                    Ok(created)
                })
            };
            match create_res {
                Ok(handles) => shared_host_handles = handles,
                Err(err) => {
                    let codec_rollback_ok = match &self.codecs {
                        Some(codecs) => {
                            run_on_scoped_thread(|| codecs.release_device_buffers()).is_ok()
                        }
                        None => true,
                    };
                    if !codec_rollback_ok {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                        return Err(invalid(format!(
                            "shared host KV wake failed ({err}) and GPU KV codec rollback could not restore sleeping state"
                        )));
                    }
                    let err = if is_cuda_oom(&err) {
                        Error::admission(
                            AdmissionError::Capacity,
                            format!("insufficient host memory to wake shared KV cache: {err}"),
                        )
                    } else {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                        err
                    };
                    return Err(err);
                }
            }
        }
        // Phase 1b: stage VMM physical backing, multi-VA aliases, P2P grants, and weight restore
        // across every rank on scoped threads. Keep backups and `sleeping_level` intact until
        // every rank succeeds so a CUDA OOM on any rank rolls back cleanly and remains retryable.
        let shared_ref = &shared_host_handles;
        let staged_results: Vec<Result<(WakeOutcome, Vec<(String, u64, usize)>)>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = states
                    .iter_mut()
                    .map(|guard| {
                        let state: &mut RankVmmState = &mut **guard;
                        scope.spawn(move || state.wake_remap_and_restore_staged(shared_ref))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Error::execution(
                                ExecutionError::Worker,
                                "VMM wake rank worker thread panicked",
                            ))
                        })
                    })
                    .collect()
            });
        let mut release_err: Option<Error> = None;
        if !shared_host_handles.is_empty()
            && let Some(rank0) = states.first()
        {
            let driver = Arc::clone(&rank0.driver);
            let context_addr = rank0.context as usize;
            let handles_to_release: Vec<u64> = shared_host_handles.drain().map(|(_, h)| h).collect();
            let res = run_on_scoped_thread(move || -> Result<()> {
                unsafe {
                    driver.check(
                        "cuCtxSetCurrent(shared_host_kv_release)",
                        (driver.context_set)(context_addr as Handle),
                    )?;
                    let mut first_rel_err: Option<Error> = None;
                    for handle in handles_to_release {
                        let rc = (driver.physical_release)(handle);
                        if let Err(err) = driver.check("cuMemRelease(shared_host_kv)", rc) {
                            first_rel_err.get_or_insert(err);
                        }
                    }
                    if let Some(err) = first_rel_err {
                        return Err(err);
                    }
                }
                Ok(())
            });
            if let Err(err) = res {
                release_err = Some(err);
            }
        }
        let mut first_admission_err: Option<Error> = None;
        let mut first_non_retryable_err: Option<Error> = None;
        let mut restored_bytes = 0u64;
        let mut staged_per_rank: Vec<Option<Vec<(String, u64, usize)>>> =
            Vec::with_capacity(states.len());
        for res in staged_results {
            match res {
                Ok((outcome, staged)) => {
                    restored_bytes = restored_bytes.saturating_add(outcome.restored_bytes);
                    staged_per_rank.push(Some(staged));
                }
                Err(err) => {
                    staged_per_rank.push(None);
                    if matches!(err, Error::Admission(_)) {
                        first_admission_err.get_or_insert(err);
                    } else {
                        first_non_retryable_err.get_or_insert(err);
                    }
                }
            }
        }
        // A rank's own non-retryable wake error stays primary; a shared host handle release
        // failure still outranks a retryable admission error.
        if let Some(err) = release_err {
            first_non_retryable_err.get_or_insert(err);
        }
        let first_err = first_non_retryable_err.or(first_admission_err);
        if let Some(err) = first_err {
            // Roll back any rank that succeeded in Phase 1 and release reallocated GPU codec
            // scratch while persistent workers remain paused, so the entire model remains cleanly
            // sleeping with all host/tuning backups preserved for a retry.
            let rollback_ok = std::thread::scope(|scope| {
                let handles: Vec<_> = states
                    .iter_mut()
                    .zip(staged_per_rank.iter())
                    .filter_map(|(guard, staged)| {
                        let staged = staged.as_deref()?;
                        let state: &mut RankVmmState = &mut **guard;
                        Some(scope.spawn(move || state.unmap_staged(staged)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .all(|h| h.join().ok().is_some_and(|r| r.is_ok()))
            });
            let codec_rollback_ok = match &self.codecs {
                Some(codecs) => run_on_scoped_thread(|| codecs.release_device_buffers()).is_ok(),
                None => true,
            };
            if !rollback_ok || !codec_rollback_ok {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(invalid(format!(
                    "wake failed ({err}) and partial rollback could not restore sleeping state across all ranks and GPU KV codecs"
                )));
            }
            if !matches!(err, Error::Admission(_)) {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(err);
        }
        // Phase 2: reset and restart async-transfer workers, replay startup tuning graphs to
        // rebuild pool directories, and start persistent workers once every rank's mappings,
        // peer grants, and GPU codec buffers are live.
        if let Err(err) = run_across_ranks(&mut states, |state| state.wake_workers_and_tuning()) {
            let any_undrained = states.iter().any(|s| s.undrained_wake_work);
            if any_undrained {
                self.undrained_work.store(true, Ordering::Release);
            }
            for state in &mut states {
                state.poisoned = true;
                if any_undrained {
                    state.undrained_wake_work = true;
                }
            }
            return Err(err);
        }
        // Commit wake: all ranks are remapped, restored, and workers are running.
        for state in &mut states {
            state.commit_wake();
        }
        self.codec_reclaimed_bytes.store(0, Ordering::Release);
        Ok(WakeOutcome {
            restored_bytes: restored_bytes.saturating_add(codec_restored_bytes),
        })
    }

    fn has_undrained_work(&self) -> bool {
        if self.undrained_work.load(Ordering::Acquire) {
            return true;
        }
        let Ok(ranks) = self.upgrade_ranks() else {
            return false;
        };
        ranks.iter().any(|rank| {
            rank.lock()
                .unwrap_or_else(|e| e.into_inner())
                .has_undrained_wake_work()
        })
    }
}

fn run_on_scoped_thread<T: Send>(op: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        scope.spawn(op).join().unwrap_or_else(|_| {
            Err(Error::execution(
                ExecutionError::Worker,
                "VMM sleep/wake helper thread panicked",
            ))
        })
    })
}

fn run_across_ranks(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<()> + Sync,
) -> Result<()> {
    let _ = run_across_ranks_collect(states, op)?;
    Ok(())
}

fn run_across_ranks_collect<T: Send>(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    std::thread::scope(|scope| {
        let op = &op;
        let handles: Vec<_> = states
            .iter_mut()
            .map(|guard| {
                let state: &mut RankVmmState = &mut **guard;
                scope.spawn(move || op(state))
            })
            .collect();
        let mut results = Vec::with_capacity(handles.len());
        let mut first_err = None;
        for handle in handles {
            let outcome = handle.join().unwrap_or_else(|_| {
                Err(Error::execution(
                    ExecutionError::Worker,
                    "VMM sleep/wake rank worker thread panicked",
                ))
            });
            match outcome {
                Ok(value) => results.push(value),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(results)
    })
}

fn finalize_backup_rollback(backup_err: Error, resume_result: Result<()>) -> (Error, bool) {
    match resume_result {
        Ok(()) => (backup_err, false),
        Err(resume_err) => (
            invalid(format!(
                "sleep backup failed ({backup_err}) and worker resume rollback failed: {resume_err}"
            )),
            true,
        ),
    }
}

/// Pure helper classifying whether `address..address+nbytes` overlaps `roce_range`.
pub(super) fn range_overlaps(start: u64, nbytes: u64, other_start: u64, other_nbytes: u64) -> bool {
    if nbytes == 0 || other_nbytes == 0 {
        return false;
    }
    let end = start.saturating_add(nbytes);
    let other_end = other_start.saturating_add(other_nbytes);
    start < other_end && other_start < end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_overlap_identifies_roce_counter_allocations() {
        assert!(range_overlaps(0x1000, 0x2000, 0x1800, 64));
        assert!(range_overlaps(0x1000, 0x2000, 0x1000, 0x2000));
        assert!(!range_overlaps(0x1000, 0x2000, 0x3000, 64));
        assert!(!range_overlaps(0x1000, 0x2000, 0x1800, 0));
        assert!(!range_overlaps(0x1000, 0, 0x1000, 64));
    }

    #[test]
    fn sleep_level_parsing_accepts_only_one_and_two() {
        assert_eq!(SleepLevel::from_u8(1).unwrap(), SleepLevel::Level1);
        assert_eq!(SleepLevel::from_u8(2).unwrap(), SleepLevel::Level2);
        assert!(SleepLevel::from_u8(0).is_err());
        assert!(SleepLevel::from_u8(3).is_err());
    }

    #[test]
    fn slice_from_backups_extracts_covered_tuning_spans_without_duplicate_copy() {
        let backups = vec![(0x1000, vec![10, 11, 12, 13, 14, 15, 16, 17])];
        assert!(span_covered_by(&backups, 0x1002, 4));
        assert_eq!(
            slice_from_backups(&backups, 0x1002, 4),
            Some(&[12, 13, 14, 15][..])
        );
        assert!(!span_covered_by(&backups, 0x1006, 4));
        assert_eq!(slice_from_backups(&backups, 0x2000, 4), None);
    }

    #[test]
    fn host_oom_and_cuda_oom_classify_as_recoverable_capacity() {
        let host_err = allocate_host_backup(usize::MAX).unwrap_err();
        assert!(matches!(
            host_err,
            Error::Admission(AdmissionError::Capacity(_))
        ));
        let cuda_oom = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            description: "out of memory".into(),
        }));
        assert!(is_cuda_oom(&cuda_oom));
        let cuda_other = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 700,
            name: "CUDA_ERROR_ILLEGAL_ADDRESS".into(),
            description: "illegal address".into(),
        }));
        assert!(!is_cuda_oom(&cuda_other));
    }

    fn base_validation_input(level: SleepLevel) -> SleepValidationInput {
        SleepValidationInput {
            poisoned: false,
            has_non_vmm_device_allocations: false,
            integrated: false,
            multi_host: false,
            has_async_transfers: false,
            has_wake_tuning_graphs: false,
            has_unhealthy_async_transfers: false,
            sleeping_level: None,
            has_reload_plan: true,
            level,
        }
    }

    #[test]
    fn validate_sleepable_gates_async_transfers_integrated_l1_and_poisoned_states() {
        // Non-VMM device allocations reject both levels.
        let err = validate_sleepable_state(SleepValidationInput {
            has_non_vmm_device_allocations: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));

        // Multi-host distributed clusters with async transfers reject sleep at both levels even
        // when referenced tuning graphs exist (wake tuning replay is not yet cross-host coordinated).
        for level in [SleepLevel::Level1, SleepLevel::Level2] {
            let err = validate_sleepable_state(SleepValidationInput {
                multi_host: true,
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(level)
            })
            .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
            assert!(err.to_string().contains("multi-host"), "{err}");

            // Multi-host clusters WITHOUT async transfers stay sleepable.
            assert!(
                validate_sleepable_state(SleepValidationInput {
                    multi_host: true,
                    ..base_validation_input(level)
                })
                .is_ok()
            );
        }

        // Async transfers without referenced startup tuning graphs stay rejected at both levels.
        for level in [SleepLevel::Level1, SleepLevel::Level2] {
            let err = validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: false,
                ..base_validation_input(level)
            })
            .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        }

        // Async transfers WITH referenced startup tuning graphs are sleepable at both levels on
        // single-host discrete GPUs, and at level 2 on integrated GPUs.
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level1)
            })
            .is_ok()
        );
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );
        assert!(
            validate_sleepable_state(SleepValidationInput {
                integrated: true,
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Faulted or stopped async-transfer channels block sleep entry cleanly.
        let err = validate_sleepable_state(SleepValidationInput {
            has_async_transfers: true,
            has_wake_tuning_graphs: true,
            has_unhealthy_async_transfers: true,
            ..base_validation_input(SleepLevel::Level2)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Worker(_))));

        // Unified-memory integrated GPUs (GB10 / Jetson) reject level-1 sleep and point to level-2.
        let err = validate_sleepable_state(SleepValidationInput {
            integrated: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        let err = validate_sleepable_state(SleepValidationInput {
            integrated: true,
            has_async_transfers: true,
            has_wake_tuning_graphs: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        assert!(
            validate_sleepable_state(SleepValidationInput {
                integrated: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Sleeping at level 2 rejects level-1 upgrade with Invalid while allowing idempotent level 2.
        let err = validate_sleepable_state(SleepValidationInput {
            sleeping_level: Some(SleepLevel::Level2),
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));
        assert!(
            validate_sleepable_state(SleepValidationInput {
                sleeping_level: Some(SleepLevel::Level2),
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Missing reload metadata rejects level 2 while allowing level 1 on discrete GPUs.
        let err = validate_sleepable_state(SleepValidationInput {
            has_reload_plan: false,
            ..base_validation_input(SleepLevel::Level2)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_reload_plan: false,
                ..base_validation_input(SleepLevel::Level1)
            })
            .is_ok()
        );

        // Poisoned state fails closed on any sleep level.
        let err = validate_sleepable_state(SleepValidationInput {
            poisoned: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Execution(_)));
        assert!(validate_sleepable_state(base_validation_input(SleepLevel::Level1)).is_ok());
        assert!(validate_sleepable_state(base_validation_input(SleepLevel::Level2)).is_ok());
    }

    #[test]
    fn level1_host_headroom_check_guards_discrete_backups_and_points_to_level2() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        // Zero backup bytes pass even without a host RAM snapshot; nonzero backup bytes fail closed
        // when the host RAM snapshot is unavailable.
        assert!(
            validate_level1_host_headroom(0, Some(MemorySnapshot { free: 0, total: 64 * gib }))
                .is_ok()
        );
        assert!(validate_level1_host_headroom(0, None).is_ok());
        let unavailable_err = validate_level1_host_headroom(100 * gib, None).unwrap_err();
        assert!(matches!(
            unavailable_err,
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert!(
            unavailable_err.to_string().contains("100.00 GiB")
                && unavailable_err.to_string().contains("level=2"),
            "{unavailable_err}"
        );

        // On a 128 GiB host, headroom is 2 GiB (min(2 GiB, total / 32)).
        let total = 128 * gib;
        let headroom = flare_selene::offload::host_service_headroom_bytes(total);
        assert_eq!(headroom, 2 * gib);
        let req = 40 * gib;
        assert!(
            validate_level1_host_headroom(
                req,
                Some(MemorySnapshot {
                    free: req + headroom,
                    total,
                }),
            )
            .is_ok()
        );
        let err = validate_level1_host_headroom(
            req,
            Some(MemorySnapshot {
                free: req + headroom - 1,
                total,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        assert!(err.to_string().contains("40.00 GiB"), "{err}");
        assert!(err.to_string().contains("2048 MiB"), "{err}");

        let err = validate_level1_host_headroom(
            req,
            Some(MemorySnapshot {
                free: 41 * gib,
                total,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        assert!(
            err.to_string()
                .contains("requires 40.00 GiB plus 2048 MiB host headroom, available 41.00 GiB"),
            "{err}"
        );

        // Small host (<= 16 GiB) uses 64 MiB headroom.
        let small_total = 16 * gib;
        assert_eq!(
            flare_selene::offload::host_service_headroom_bytes(small_total),
            64 * mib
        );
        assert!(
            validate_level1_host_headroom(
                4 * gib,
                Some(MemorySnapshot {
                    free: 4 * gib + 64 * mib,
                    total: small_total,
                }),
            )
            .is_ok()
        );
        assert!(matches!(
            validate_level1_host_headroom(
                4 * gib,
                Some(MemorySnapshot {
                    free: 4 * gib + 64 * mib - 1,
                    total: small_total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));

        // Overflowing backup request returns Capacity error instead of panicking.
        assert!(matches!(
            validate_level1_host_headroom(
                u64::MAX,
                Some(MemorySnapshot {
                    free: total,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
    }

    #[test]
    fn planned_level1_backup_bytes_excludes_device_pool_and_avoids_double_counting_tuning_spans() {
        let fixed = vec![
            FixedVmmAllocation {
                name: "weights".into(),
                address: 0x10_0000,
                nbytes: 4096,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "tiered_moe_device_pool".into(),
                address: 0x20_0000,
                nbytes: 16 << 20,
                pinned: false,
                preserve_in_level1: false,
                zero_on_level2_wake: true,
            },
            FixedVmmAllocation {
                name: "roce_counters".into(),
                address: 0x30_0000,
                nbytes: 4096,
                pinned: true,
                preserve_in_level1: false,
                zero_on_level2_wake: false,
            },
        ];
        // First span is inside `weights` (not double-counted); second is uncovered (+256 bytes).
        let tuning_spans = [(0x10_0100, 128), (0x40_0000, 256), (0x50_0000, 0)];
        assert_eq!(planned_level1_backup_bytes(&fixed, &tuning_spans), 4096 + 256);
    }

    #[test]
    fn validate_ranks_host_headroom_skips_level2_and_idempotent_level1_and_sums_ranks() {
        let gib = 1u64 << 30;
        let total = 128 * gib;
        let headroom = flare_selene::offload::host_service_headroom_bytes(total);
        // Level 2 never requires host backups, even with zero free RAM or missing snapshot.
        assert!(
            validate_ranks_host_headroom([(None, 40 * gib)], SleepLevel::Level2, None).is_ok()
        );
        // Already sleeping at level 1 across all ranks skips preflight (idempotent L1 sleep).
        assert!(
            validate_ranks_host_headroom(
                [
                    (Some(SleepLevel::Level1), 40 * gib),
                    (Some(SleepLevel::Level1), 40 * gib),
                ],
                SleepLevel::Level1,
                Some(MemorySnapshot { free: 0, total }),
            )
            .is_ok()
        );
        // Mixed sleep states do NOT skip preflight.
        assert!(matches!(
            validate_ranks_host_headroom(
                [(Some(SleepLevel::Level1), 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 40 * gib,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
        // Awake multi-rank backup requirements sum across ranks and fail closed on None.
        assert!(matches!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 50 * gib + headroom - 1,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
        assert!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 50 * gib + headroom,
                    total,
                }),
            )
            .is_ok()
        );
        assert!(matches!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                None,
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
    }

    #[test]
    fn remaining_wake_tuning_budget_enforces_aggregate_deadline() {
        let now = Instant::now();
        let future = now + Duration::from_secs(12);
        assert_eq!(
            remaining_wake_tuning_budget(future, now),
            Some(Duration::from_secs(12))
        );
        assert_eq!(remaining_wake_tuning_budget(now, now), None);
        assert_eq!(remaining_wake_tuning_budget(now, future), None);
    }

    #[test]
    fn prepare_downgrade_tuning_spans_extracts_missing_spans_without_mutating_inputs() {
        let backups = vec![(0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8])];
        let existing = vec![(0x1000, vec![1, 2])];
        let spans = vec![(0x1000, 2), (0x1004, 4), (0x1004, 4), (0x2000, 4)];
        let extracted = prepare_downgrade_tuning_spans(&spans, &existing, &backups).unwrap();
        assert_eq!(extracted, vec![(0x1004, vec![5, 6, 7, 8])]);
        // Original backups and existing tuning slices remain untouched until commit.
        assert_eq!(backups[0].1.len(), 8);
        assert_eq!(existing.len(), 1);
    }

    #[test]
    fn aggregate_rank_sleep_status_fails_closed_on_mixed_rank_levels() {
        let awake = aggregate_rank_sleep_status([(None, 0, 0, 0), (None, 0, 0, 0)]);
        assert!(!awake.is_sleeping);
        assert_eq!(awake.level, None);

        let l1 = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(l1.is_sleeping);
        assert_eq!(l1.level, Some(1));
        assert_eq!(l1.reclaimed_bytes, 300);
        assert_eq!(l1.kept_mapped_bytes, 30);
        assert_eq!(l1.host_backup_bytes, 110);

        let mixed_levels = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level2), 100, 10, 0),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(mixed_levels.is_sleeping);
        assert_eq!(mixed_levels.level, None);

        let mixed_awake = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (None, 0, 0, 0),
        ]);
        assert!(mixed_awake.is_sleeping);
        assert_eq!(mixed_awake.level, None);
    }

    #[test]
    fn empty_rank_controller_rejects_sleep_and_wake() {
        let controller = ModelSleepController::new(Vec::new());
        assert!(!controller.status().is_sleeping);
        assert!(!controller.has_undrained_work());
        assert!(matches!(
            controller.validate(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.sleep(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.wake(),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn backup_rollback_poisons_and_fails_closed_when_worker_resume_fails() {
        let oom = Error::admission(AdmissionError::Capacity, "host backup OOM");
        let (err, poison) = finalize_backup_rollback(oom.clone(), Ok(()));
        assert!(!poison);
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));

        let resume_err = invalid("cuGraphLaunch(persistent_worker) failed");
        let (err, poison) = finalize_backup_rollback(oom, Err(resume_err));
        assert!(poison);
        assert!(matches!(err, Error::Execution(_)));
        assert!(err.to_string().contains("worker resume rollback failed"));
    }

    #[test]
    fn shared_cache_chunk_properties_selects_tier_location_and_rejects_missing_host_location() {
        let device_props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device: 2 },
            windows: null_mut(),
            flags: [0; 8],
        };
        let host_loc = Location { kind: 3, device: 1 };

        let dev = shared_cache_chunk_properties(ChunkTier::Device, &device_props, Some(host_loc))
            .unwrap();
        assert_eq!(dev.location, device_props.location);
        assert_eq!(dev.kind, 1);

        let host = shared_cache_chunk_properties(ChunkTier::Host, &device_props, Some(host_loc))
            .unwrap();
        assert_eq!(host.location, host_loc);
        assert_eq!(host.kind, 1);

        let missing = shared_cache_chunk_properties(ChunkTier::Host, &device_props, None)
            .err()
            .expect("host chunk without host_location must fail");
        assert!(matches!(missing, Error::Execution(_)));
    }

    #[test]
    fn live_cuda_vmm_sleep_wake_async_transfer_replays_tuning_graph_and_resets_channel() {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::async_transfer::{
            BOUNCE_HOST_OFFSET, ChannelConfig, ChannelState, ControlHeader, ExtentEntry,
            HEADER_BYTES, Opcode, Priority, TransferCommand, host_completions_offset,
            required_control_bytes,
        };
        use crate::runtime_core::driver::{
            Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMHOSTREGISTER_DEVICEMAP, MemsetParams,
        };

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;

        // Allocate aligned fixed-VA CUDA VMM slabs:
        // - `weights` (preserve_in_level1 = true): static payload + device_completions + status_buffer
        // - `device_pool` (preserve_in_level1 = false, zero_on_level2_wake = true): reloadable pool
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let pool_bytes = weights_bytes * 2;
        let total_va = weights_bytes + pool_bytes;
        let mut base_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut base_va, total_va, gran, 0, 0),
                )
                .unwrap();
        }
        let weights_va = base_va;
        let pool_va = base_va + weights_bytes as u64;
        let dev_comp_va = weights_va + 4096;
        let status_va = weights_va + 8192;

        let map_slab = |va: u64, nbytes: usize| unsafe {
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate(test)",
                    (driver.physical_create)(&mut physical, nbytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(va, nbytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap(test)", mapped).unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check(
                    "cuMemSetAccess(test)",
                    (driver.access)(va, nbytes, &access, 1),
                )
                .unwrap();
            driver
                .check("cuMemsetD8_v2(test)", (driver.zero)(va, 0, nbytes))
                .unwrap();
        };
        map_slab(weights_va, weights_bytes);
        map_slab(pool_va, pool_bytes);

        // Write a known static payload pattern at `weights_va..weights_va + 4096`.
        let static_pattern: Vec<u8> = (0..4096usize).map(|i| ((i * 37) ^ 0x5A) as u8).collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2(static_pattern)",
                    (driver.upload)(weights_va, static_pattern.as_ptr().cast(), static_pattern.len()),
                )
                .unwrap();
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
        }

        // Create a real O_DIRECT extent file with two 64 KiB extents.
        let dir = std::env::temp_dir().join(format!("flare-vmm-sleep-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes = 64 * 1024usize;
        let ext0: Vec<u8> = (0..extent_bytes).map(|i| (0x11u8).wrapping_add(i as u8)).collect();
        let ext1: Vec<u8> = (0..extent_bytes).map(|i| (0x99u8).wrapping_add(i as u8)).collect();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(&ext0).unwrap();
            f.write_all(&ext1).unwrap();
            f.sync_all().unwrap();
        }
        let opened_file = {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&file_path)
                    .unwrap()
            }
            #[cfg(not(target_os = "linux"))]
            {
                std::fs::File::open(&file_path).unwrap()
            }
        };
        let io_backend =
            crate::async_transfer::io_backend::from_direct_files(vec![opened_file]).unwrap();

        // Map and CUDA-register the AsyncTransfer control region.
        let ring_capacity = 32u32;
        let completion_slots = 16u32;
        let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
        let ctrl_alloc_bytes = ctrl_bytes.next_multiple_of(4096);
        let ctrl_addr = crate::os::map_host(ctrl_alloc_bytes).unwrap();
        unsafe {
            driver
                .check(
                    "cuMemHostRegister_v2(ctrl)",
                    (driver.host_register)(
                        ctrl_addr as Handle,
                        ctrl_alloc_bytes,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
        }
        let channel = unsafe {
            AsyncTransferRuntime::new(
                ChannelConfig {
                    name: "test_pool".into(),
                    rank: 0,
                    device_pool_base: pool_va,
                    device_pool_bytes: pool_bytes as u64,
                    host_pool_bytes: 0,
                    control_address: ctrl_addr,
                    control_bytes: ctrl_bytes,
                    device_completions_base: dev_comp_va,
                    completion_slots,
                    ring_capacity,
                    alignment: 4096,
                    extents: vec![
                        ExtentEntry {
                            file_index: 0,
                            offset: 0,
                            nbytes: extent_bytes as u64,
                        },
                        ExtentEntry {
                            file_index: 0,
                            offset: extent_bytes as u64,
                            nbytes: extent_bytes as u64,
                        },
                    ],
                },
                Arc::clone(&driver),
                context,
                device,
                io_backend,
            )
            .unwrap()
        };
        channel.start().unwrap();

        // Build real CUDA graph executables with `cuGraphAddMemsetNode`:
        // - `good_exec`: writes `0` to `status_va` (device) and fills `pool_va..+4096` with `0xA5`.
        // - `mapped_host_exec`: writes `0` to an unaligned `MappedHost` status word (proving
        //   `cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoHAsync_v2` support non-device, unaligned statuses
        //   and multi-graph aggregate-deadline replay).
        // - `bad_exec`: writes `7` to `status_va`.
        let status_host_va = crate::os::map_host(4096).unwrap();
        unsafe {
            driver
                .check(
                    "cuMemHostRegister_v2(status_host)",
                    (driver.host_register)(
                        status_host_va as Handle,
                        4096,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
        }
        let unaligned_host_status_va = (status_host_va as u64) + 2;
        let build_memset_graph =
            |dest_status_va: u64, status_val: u32, byte_memset: bool, write_pool_marker: bool| -> Handle {
                unsafe {
                    let mut graph = null_mut();
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let mut status_node = null_mut();
                    let status_params = if byte_memset {
                        MemsetParams {
                            destination: dest_status_va,
                            pitch: 4,
                            value: status_val,
                            element_size: 1,
                            width: 4,
                            height: 1,
                        }
                    } else {
                        MemsetParams {
                            destination: dest_status_va,
                            pitch: 4,
                            value: status_val,
                            element_size: 4,
                            width: 1,
                            height: 1,
                        }
                    };
                    driver
                        .check(
                            "cuGraphAddMemsetNode(status)",
                            (driver.graph_memset)(
                                &mut status_node,
                                graph,
                                std::ptr::null(),
                                0,
                                &status_params,
                                context,
                            ),
                        )
                        .unwrap();
                    if write_pool_marker {
                        let mut marker_node = null_mut();
                        let marker_params = MemsetParams {
                            destination: pool_va,
                            pitch: 4096,
                            value: 0xA5,
                            element_size: 1,
                            width: 4096,
                            height: 1,
                        };
                        driver
                            .check(
                                "cuGraphAddMemsetNode(marker)",
                                (driver.graph_memset)(
                                    &mut marker_node,
                                    graph,
                                    std::ptr::null(),
                                    0,
                                    &marker_params,
                                    context,
                                ),
                            )
                            .unwrap();
                    }
                    let mut exec = null_mut();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut exec, graph, 0),
                        )
                        .unwrap();
                    driver
                        .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                        .unwrap();
                    exec
                }
            };
        let good_exec = build_memset_graph(status_va, 0, false, true);
        let mapped_host_exec = build_memset_graph(unaligned_host_status_va, 0, true, false);
        let bad_exec = build_memset_graph(status_va, 7, false, false);

        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".into(), vec![(weights_va, weights_bytes)]);
        active_mappings.insert("device_pool".into(), vec![(pool_va, pool_bytes)]);
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".into(), weights_va);
        allocation_bases.insert("device_pool".into(), pool_va);

        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: vec![Arc::clone(&channel)],
            wake_tuning_graphs: vec![
                WakeTuningGraph {
                    name: "test_pool_init".into(),
                    executable: good_exec,
                    status_address: status_va,
                },
                WakeTuningGraph {
                    name: "test_host_status_init".into(),
                    executable: mapped_host_exec,
                    status_address: unaligned_host_status_va,
                },
            ],
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![
                FixedVmmAllocation {
                    name: "device_pool".into(),
                    address: pool_va,
                    nbytes: pool_bytes,
                    pinned: false,
                    preserve_in_level1: false,
                    zero_on_level2_wake: true,
                },
                FixedVmmAllocation {
                    name: "weights".into(),
                    address: weights_va,
                    nbytes: weights_bytes,
                    pinned: false,
                    preserve_in_level1: true,
                    zero_on_level2_wake: false,
                },
            ],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            sleeping_level: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            tuning_backups: Vec::new(),
        }));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);
        assert!(!controller.has_undrained_work());

        let host_comp_off = host_completions_offset(ring_capacity).unwrap() as usize;
        let read_host_comp = |slot: u32| -> u64 {
            unsafe {
                let p = (ctrl_addr + host_comp_off) as *const AtomicU64;
                (*p.add(slot as usize)).load(Ordering::Acquire)
            }
        };
        let read_dev_comp = |slot: u32| -> u64 {
            let mut raw = [0u8; 8];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(dev_comp)",
                        (driver.download)(raw.as_mut_ptr().cast(), dev_comp_va + u64::from(slot) * 8, 8),
                    )
                    .unwrap();
            }
            u64::from_le_bytes(raw)
        };
        let push_cmd = |cmd: TransferCommand| unsafe {
            let hdr = &*(ctrl_addr as *const ControlHeader);
            let tail = hdr.cmd_tail.load(Ordering::Relaxed);
            let slot_ptr = ((ctrl_addr + HEADER_BYTES) as *mut TransferCommand)
                .add((tail & (ring_capacity as u64 - 1)) as usize);
            std::ptr::write_volatile(slot_ptr, cmd);
            hdr.cmd_tail.store(tail + 1, Ordering::Release);
        };

        if integrated {
            // Integrated GPUs must reject level-1 sleep up front without mutating state.
            let err = controller.validate(SleepLevel::Level1).unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
            assert!(err.to_string().contains("level=2"), "{err}");
            assert!(controller.sleep(SleepLevel::Level1).is_err());
        } else {
            // 1. Pre-sleep demand transfer into DEVICE_POOL with cookie 500 and epoch 5.
            unsafe {
                let hdr = &*(ctrl_addr as *const ControlHeader);
                hdr.active_epoch.store(5, Ordering::Release);
            }
            push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 65536,
                nbytes: extent_bytes as u64,
                epoch: 5,
                signal_value: 500,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while read_host_comp(1) < 500 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(read_host_comp(1), 500);
            assert_eq!(read_dev_comp(1), 500);

            // 2. Level-1 sleep: skips backing up DEVICE_POOL while reclaiming both slabs.
            let slept = controller.sleep(SleepLevel::Level1).unwrap();
            assert_eq!(slept.level, 1);
            assert_eq!(slept.host_backup_bytes, weights_bytes as u64);
            assert_eq!(slept.reclaimed_bytes, (weights_bytes + pool_bytes) as u64);
            assert_eq!(channel.state(), ChannelState::Idle);

            // 3. Wake: remaps VMM, restores static weights, zeroes DEVICE_POOL + device_completions,
            //    resets ControlHeader ring/epoch/host_completions, restarts channel, and replays
            //    `test_pool_init` (writing 0xA5 into pool_va..+4096 and status = 0).
            let woke = controller.wake().unwrap();
            assert_eq!(woke.restored_bytes, (weights_bytes + pool_bytes) as u64);
            assert_eq!(channel.state(), ChannelState::Running);

            unsafe {
                let hdr = &*(ctrl_addr as *const ControlHeader);
                assert_eq!(hdr.cmd_tail.load(Ordering::Acquire), 0);
                assert_eq!(hdr.cmd_head.load(Ordering::Acquire), 0);
                assert_eq!(hdr.active_epoch.load(Ordering::Acquire), 0);
            }
            assert_eq!(read_host_comp(1), 0);
            assert_eq!(read_dev_comp(1), 0);
            assert_eq!(channel.snapshot().completed_cmds, 1);

            // Verify static weights survived, pool marker was written by replayed tuning graph,
            // and the prior extent region at offset 65536 was zeroed on wake.
            let mut weights_readback = vec![0u8; static_pattern.len()];
            let mut marker_readback = vec![0u8; 4096];
            let mut zero_readback = vec![1u8; extent_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(weights)",
                        (driver.download)(
                            weights_readback.as_mut_ptr().cast(),
                            weights_va,
                            weights_readback.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(marker)",
                        (driver.download)(
                            marker_readback.as_mut_ptr().cast(),
                            pool_va,
                            marker_readback.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(pool_zero)",
                        (driver.download)(
                            zero_readback.as_mut_ptr().cast(),
                            pool_va + 65536,
                            zero_readback.len(),
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(weights_readback, static_pattern);
            assert!(marker_readback.iter().all(|&b| b == 0xA5));
            assert!(zero_readback.iter().all(|&b| b == 0));

            // 4. Post-wake demand transfer with LOWER cookie (42 < 500) and LOWER epoch (1 < 5)
            //    must complete cleanly and write extent 1 bytes into remapped DEVICE_POOL.
            push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Prefetch as u32,
                extent_id: 1,
                completion_slot: 1,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 65536,
                nbytes: extent_bytes as u64,
                epoch: 1,
                signal_value: 42,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while read_host_comp(1) < 42 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(read_host_comp(1), 42);
            assert_eq!(read_dev_comp(1), 42);
            assert_eq!(channel.snapshot().completed_cmds, 2);
            assert_eq!(channel.snapshot().canceled_cmds, 0);

            let mut ext1_readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext1)",
                        (driver.download)(
                            ext1_readback.as_mut_ptr().cast(),
                            pool_va + 65536,
                            ext1_readback.len(),
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(ext1_readback, ext1);

            // 5. Nonzero wake tuning status fails wake cleanly and poisons the controller.
            vmm.lock().unwrap().wake_tuning_graphs[0].executable = bad_exec;
            controller.sleep(SleepLevel::Level1).unwrap();
            let err = controller.wake().unwrap_err();
            assert!(matches!(err, Error::Execution(ExecutionError::Worker(_))));
            assert!(err.to_string().contains("failed with status 7"), "{err}");
            assert!(controller.validate(SleepLevel::Level1).is_err());
            assert!(controller.wake().is_err());
        }

        // Verify undrained wake work propagates through `ModelSleepController::has_undrained_work`.
        assert!(!controller.has_undrained_work());
        vmm.lock().unwrap().undrained_wake_work = true;
        assert!(controller.has_undrained_work());
        vmm.lock().unwrap().undrained_wake_work = false;
        assert!(!controller.has_undrained_work());

        // Clean teardown in strict order: stop channel -> invalidate control -> detach VMM -> unmap -> destroy.
        channel.stop().unwrap();
        channel.invalidate_control();
        let remaining = vmm.lock().unwrap().take_teardown_mappings();
        assert!(vmm.lock().unwrap().poisoned);
        assert!(vmm.lock().unwrap().wake_tuning_graphs.is_empty());
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.executable_destroy)(bad_exec);
            let _ = (driver.executable_destroy)(mapped_host_exec);
            let _ = (driver.executable_destroy)(good_exec);
            let _ = (driver.release_address)(base_va, total_va);
            let _ = (driver.host_unregister)(status_host_va as Handle);
            crate::os::unmap_host(status_host_va, 4096);
            let _ = (driver.host_unregister)(ctrl_addr as Handle);
            crate::os::unmap_host(ctrl_addr, ctrl_alloc_bytes);
            let _ = (driver.context_destroy)(context);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_cuda_vmm_sleep_wake_releases_gpu_codec_with_persistent_worker_and_preserves_downgrade_bytes() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use crate::runtime_core::driver::{
            Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMHOSTREGISTER_DEVICEMAP, KernelParams,
        };
        use crate::runtime_core::persistent_worker::PersistentWorkerRuntime;
        use flare_selene::shared::{
            codec::{Encoding, Field, Plan},
            gpu_codec::{DeviceSpan, GpuPlan},
            wire::{PackedUnit, packed_unit::Representation},
        };
        use std::sync::atomic::AtomicU64;

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut major = 0i32;
        let mut minor = 0i32;
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(MAJOR)",
                    (driver.device_attribute)(&mut major, 75, device),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(MINOR)",
                    (driver.device_attribute)(&mut minor, 76, device),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;

        let nvcc = ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-vmm-codec-worker-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");

        // 1. Compile the real GPU KV codec cubin and a spinning persistent worker kernel.
        let codec_cu = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ignition/preparation/kv_codec_gpu.cu");
        let codec_cubin_path = std::env::temp_dir().join(format!("{unique}-codec.cubin"));
        let codec_compile = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                codec_cu.to_str().unwrap(),
                "-o",
                codec_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("execute nvcc for kv_codec_gpu.cu");
        assert!(
            codec_compile.status.success(),
            "nvcc failed on kv_codec_gpu.cu: {}",
            String::from_utf8_lossy(&codec_compile.stderr)
        );
        let codec_cubin = std::fs::read(&codec_cubin_path).unwrap();
        let _ = std::fs::remove_file(&codec_cubin_path);

        let worker_src = r#"
extern "C" __global__ void worker_spin(const unsigned int* stop_flag, unsigned long long* metrics) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) break;
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}
"#;
        let worker_cu = std::env::temp_dir().join(format!("{unique}-worker.cu"));
        let worker_cubin_path = std::env::temp_dir().join(format!("{unique}-worker.cubin"));
        std::fs::write(&worker_cu, worker_src).unwrap();
        let worker_compile = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                worker_cu.to_str().unwrap(),
                "-o",
                worker_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("execute nvcc for worker_spin");
        assert!(
            worker_compile.status.success(),
            "nvcc failed on worker_spin: {}",
            String::from_utf8_lossy(&worker_compile.stderr)
        );
        let worker_cubin = std::fs::read(&worker_cubin_path).unwrap();
        let _ = std::fs::remove_file(&worker_cu);
        let _ = std::fs::remove_file(&worker_cubin_path);

        // 2. Allocate one VMM slab, mapped-host persistent worker control/metrics, and persistent
        //    worker graph, plus a live `GpuRankCodec` BEFORE starting the persistent worker.
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let slab_bytes = gran.max(2 << 20);
        let mut slab_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut slab_va, slab_bytes, gran, 0, 0),
                )
                .unwrap();
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, slab_bytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(slab_va, slab_bytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap", mapped).unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check("cuMemSetAccess", (driver.access)(slab_va, slab_bytes, &access, 1))
                .unwrap();
            driver
                .check("cuMemsetD8_v2", (driver.zero)(slab_va, 0, slab_bytes))
                .unwrap();
        }
        let pattern: Vec<u8> = (0..4096usize).map(|i| ((i * 29) ^ 0xA3) as u8).collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(slab_va, pattern.as_ptr().cast(), pattern.len()),
                )
                .unwrap();
        }

        // Initialize GpuRankCodec BEFORE starting the spinning persistent worker (matching
        // ModelRuntime startup ordering).
        let codec_stream = crate::cuda::Stream::open_lowest_priority(context as usize, 0).unwrap();
        let codec_event = codec_stream.blocking_event().unwrap();
        let page_fields = [
            Field {
                offset: 0,
                length: 32_768,
                encoding: Encoding::Fp8Page512,
            },
            Field {
                offset: 32_768,
                length: 4096,
                encoding: Encoding::Bfloat16,
            },
        ];
        let page_total = 36_864usize.next_multiple_of(4096);
        let page_plan = Plan::new(page_total, &page_fields).unwrap();
        let page_gplan = GpuPlan::from_plan(&page_plan).unwrap();
        let codec = Arc::new(Mutex::new(
            crate::offload::GpuRankCodec::new(
                &page_gplan,
                &page_gplan,
                4,
                &codec_cubin,
                &codec_stream,
                &codec_event,
            )
            .unwrap(),
        ));
        let codec_bytes = codec.lock().unwrap().allocated_device_bytes();
        assert!(codec_bytes > 0);
        let shared_codecs: crate::offload::transfer::SharedGpuCodecs =
            Arc::new(Mutex::new(HashMap::new()));
        shared_codecs
            .lock()
            .unwrap()
            .insert((context as usize, 0), Arc::downgrade(&codec));
        let codec_handle = crate::offload::GpuCodecSleepHandle::from_shared(shared_codecs);

        let mut src_mem = codec_stream.mapped_host_buffer(page_total).unwrap();
        let mut dst_mem = codec_stream.mapped_host_buffer(page_total).unwrap();
        for (i, b) in src_mem.bytes_mut().iter_mut().enumerate() {
            *b = (((i * 5) / 11) % 31) as u8;
        }
        let src_addr = codec_stream.mapped_address(&src_mem).unwrap() as u64;
        let dst_addr = codec_stream.mapped_address(&dst_mem).unwrap() as u64;
        let src_spans = [DeviceSpan {
            device: src_addr,
            offset: 0,
            length: page_total,
        }];
        let dst_spans = [DeviceSpan {
            device: dst_addr,
            offset: 0,
            length: page_total,
        }];
        let profile = [0x71u8; 32];

        // Start a real spinning PersistentWorkerRuntime on a non-blocking stream in the same context.
        let worker_ctrl_host = crate::os::map_host(4096).unwrap();
        let mut worker_ctrl_dev = 0u64;
        let mut worker_module = null_mut();
        let mut worker_fn = null_mut();
        let mut worker_stream = null_mut();
        let mut worker_exec = null_mut();
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuMemHostRegister_v2(worker_ctrl)",
                    (driver.host_register)(
                        worker_ctrl_host as Handle,
                        4096,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuMemHostGetDevicePointer_v2(worker_ctrl)",
                    (driver.host_device)(&mut worker_ctrl_dev, worker_ctrl_host as Handle, 0),
                )
                .unwrap();
            driver
                .check(
                    "cuModuleLoadData(worker)",
                    (driver.module_load)(&mut worker_module, worker_cubin.as_ptr().cast()),
                )
                .unwrap();
            driver
                .check(
                    "cuModuleGetFunction(worker_spin)",
                    (driver.function)(&mut worker_fn, worker_module, c"worker_spin".as_ptr()),
                )
                .unwrap();
            driver
                .check(
                    "cuStreamCreate(worker)",
                    (driver.stream_create)(&mut worker_stream, CU_STREAM_NON_BLOCKING),
                )
                .unwrap();
            let mut graph = null_mut();
            driver
                .check("cuGraphCreate(worker)", (driver.graph_create)(&mut graph, 0))
                .unwrap();
            let mut stop_ptr = worker_ctrl_dev;
            let mut metrics_ptr = worker_ctrl_dev + 64;
            let mut args: [Handle; 2] = [
                (&mut stop_ptr as *mut u64).cast(),
                (&mut metrics_ptr as *mut u64).cast(),
            ];
            let params = KernelParams {
                function: worker_fn,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                arguments: args.as_mut_ptr(),
                extra: null_mut(),
                kernel: null_mut(),
                context: null_mut(),
            };
            let mut node = null_mut();
            driver
                .check(
                    "cuGraphAddKernelNode_v2(worker)",
                    (driver.graph_kernel)(&mut node, graph, std::ptr::null(), 0, &params),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphInstantiateWithFlags(worker)",
                    (driver.graph_instantiate)(&mut worker_exec, graph, 0),
                )
                .unwrap();
            driver
                .check("cuGraphDestroy(worker)", (driver.graph_destroy)(graph))
                .unwrap();
        }
        let persistent_worker = PersistentWorkerRuntime::new(
            "test-worker".into(),
            1,
            Arc::clone(&driver),
            context,
            worker_stream,
            worker_exec,
            worker_ctrl_host,
            worker_ctrl_host + 64,
            2,
        );
        persistent_worker.start().unwrap();
        let read_iters = || unsafe { (*((worker_ctrl_host + 64) as *const AtomicU64)).load(Ordering::Acquire) };
        let spin_deadline = Instant::now() + Duration::from_secs(5);
        while read_iters() == 0 && Instant::now() < spin_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(read_iters() > 0, "persistent worker should be actively spinning");

        // Pre-sleep encode while persistent worker is resident.
        let (pre_u, pre_pkt) = codec
            .lock()
            .unwrap()
            .encode_from_device_with(
                &page_gplan,
                PackedUnit::default(),
                &profile,
                &src_spans,
                &codec_stream,
                &codec_event,
                |u, b| (u, b.to_vec()),
            )
            .unwrap();
        assert_eq!(pre_u.representation, Representation::Packet as i32);

        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".into(), vec![(slab_va, slab_bytes)]);
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".into(), slab_va);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: Some(Arc::clone(&persistent_worker)),
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: slab_va,
                nbytes: slab_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            sleeping_level: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            tuning_backups: Vec::new(),
        }));
        let controller = ModelSleepController::new_with_codecs(
            vec![Arc::downgrade(&vmm)],
            Some(Arc::new(codec_handle.clone())),
        );

        // 3. Sleep pauses persistent worker BEFORE freeing GpuRankCodec buffers (zero deadlock)
        //    and accounts for VMM + codec reclaimed bytes.
        let sleep_level = if integrated {
            SleepLevel::Level2
        } else {
            SleepLevel::Level1
        };
        let slept = controller.sleep(sleep_level).unwrap();
        assert_eq!(codec.lock().unwrap().allocated_device_bytes(), 0);
        assert_eq!(slept.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
        assert_eq!(
            controller.status().reclaimed_bytes,
            slab_bytes as u64 + codec_bytes
        );

        // Idempotent sleep preserves codec_bytes in reclaimed_bytes.
        let idempotent = controller.sleep(sleep_level).unwrap();
        assert_eq!(idempotent.reclaimed_bytes, slab_bytes as u64 + codec_bytes);

        // 4. Wake reallocates GpuRankCodec buffers BEFORE restarting persistent worker (zero
        //    deadlock), restores weights, and restarts persistent worker cleanly.
        let woken = controller.wake().unwrap();
        assert_eq!(codec.lock().unwrap().allocated_device_bytes(), codec_bytes);
        assert_eq!(woken.restored_bytes, slab_bytes as u64 + codec_bytes);
        assert!(!controller.status().is_sleeping);
        let iters_after_wake = read_iters();
        let resume_deadline = Instant::now() + Duration::from_secs(5);
        while read_iters() <= iters_after_wake && Instant::now() < resume_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            read_iters() > iters_after_wake,
            "persistent worker must resume spinning after wake"
        );

        // Verify post-wake codec encode/decode is bit-exact while persistent worker is active.
        dst_mem.bytes_mut().fill(0x5A);
        let (post_u, post_pkt) = codec
            .lock()
            .unwrap()
            .encode_from_device_with(
                &page_gplan,
                PackedUnit::default(),
                &profile,
                &src_spans,
                &codec_stream,
                &codec_event,
                |u, b| (u, b.to_vec()),
            )
            .unwrap();
        assert_eq!(post_u.stored_crc, pre_u.stored_crc);
        assert_eq!(post_u.original_crc, pre_u.original_crc);
        assert_eq!(post_pkt, pre_pkt);
        codec
            .lock()
            .unwrap()
            .decode_to_device(
                &page_gplan,
                &[&post_pkt],
                &dst_spans,
                post_u.stored_crc,
                post_u.original_crc,
                &codec_stream,
                &codec_event,
            )
            .unwrap();
        assert_eq!(dst_mem.bytes(), src_mem.bytes());

        // 5. Verify Level 1 -> Level 2 downgrade preserves codec_reclaimed_bytes and simulated
        //    codec OOM on wake leaves VMM sleeping without re-backing up weights.
        if !integrated {
            let dir = std::env::temp_dir().join(format!("{unique}-reload"));
            std::fs::create_dir_all(&dir).unwrap();
            let reload_file = dir.join("weights.bin");
            let mut reload_bytes = vec![0u8; slab_bytes];
            reload_bytes[..pattern.len()].copy_from_slice(&pattern);
            std::fs::write(&reload_file, &reload_bytes).unwrap();
            vmm.lock().unwrap().reload_plan = Some(DeviceReloadPlan {
                source_path: reload_file,
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: Vec::new(),
            });

            let l1 = controller.sleep(SleepLevel::Level1).unwrap();
            assert_eq!(l1.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
            let l2 = controller.sleep(SleepLevel::Level2).unwrap();
            assert_eq!(l2.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
            assert_eq!(
                controller.status().reclaimed_bytes,
                slab_bytes as u64 + codec_bytes
            );

            // Simulate recoverable CUDA OOM during codec reallocation on wake: VMM stays
            // sleeping (no remap/re-backup) and a retry with the real codec succeeds cleanly.
            struct OomCodec;
            impl CodecSleepController for OomCodec {
                fn release_device_buffers(&self) -> Result<u64> {
                    Ok(0)
                }
                fn reallocate_device_buffers(&self) -> Result<u64> {
                    Err(Error::admission(
                        AdmissionError::Capacity,
                        "simulated GPU codec OOM on wake",
                    ))
                }
            }
            let oom_controller = ModelSleepController::new_with_codecs(
                vec![Arc::downgrade(&vmm)],
                Some(Arc::new(OomCodec)),
            );
            let oom_err = oom_controller.wake().unwrap_err();
            assert!(matches!(oom_err, Error::Admission(AdmissionError::Capacity(_))));
            assert!(vmm.lock().unwrap().sleeping_level == Some(SleepLevel::Level2));
            assert!(!vmm.lock().unwrap().poisoned);

            let retried = controller.wake().unwrap();
            assert_eq!(retried.restored_bytes, slab_bytes as u64 + codec_bytes);
            assert_eq!(codec.lock().unwrap().allocated_device_bytes(), codec_bytes);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Strict teardown order: stop persistent worker -> drop codec/stream -> detach VMM -> destroy.
        persistent_worker.stop().unwrap();
        persistent_worker.invalidate_metrics();
        drop(src_mem);
        drop(dst_mem);
        drop(codec);
        drop(codec_event);
        drop(codec_stream);
        let remaining = vmm.lock().unwrap().take_teardown_mappings();
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.executable_destroy)(worker_exec);
            let _ = (driver.stream_destroy)(worker_stream);
            let _ = (driver.module_unload)(worker_module);
            let _ = (driver.release_address)(slab_va, slab_bytes);
            let _ = (driver.host_unregister)(worker_ctrl_host as Handle);
            crate::os::unmap_host(worker_ctrl_host, 4096);
            let _ = (driver.context_destroy)(context);
        }
    }

    #[cfg(feature = "server")]
    #[test]
    fn live_cuda_vmm_pure_diffusion_runtime_sleep_wake_roundtrip() {
        use crate::runtime_core::driver::{Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, MemsetParams};
        use crate::scheduler::DiffusionPolicyConfig;
        use crate::server::diffusion_runtime::{
            DiffusionEvent, DiffusionRequest, DiffusionRuntime,
            tests::{MockDiffusionExecutor, test_diffusion_manifest_and_config},
        };
        use std::collections::BTreeMap;

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }

        struct CudaSleepTestGuard {
            driver: Arc<Driver>,
            context: Handle,
            stream: Handle,
            graph_exec: Handle,
            vmm: Option<Arc<Mutex<RankVmmState>>>,
            weights_va: u64,
            weights_bytes: usize,
            checked: bool,
        }

        impl CudaSleepTestGuard {
            fn cleanup_checked(&mut self) -> Result<()> {
                self.checked = true;
                unsafe {
                    self.driver
                        .check("cuCtxSetCurrent(cleanup)", (self.driver.context_set)(self.context))?;
                    let undrained = self
                        .vmm
                        .as_ref()
                        .is_some_and(|v| v.lock().unwrap().undrained_wake_work);
                    if !undrained {
                        if let Some(vmm) = self.vmm.take() {
                            let remaining = vmm.lock().unwrap().take_teardown_mappings();
                            for (addr, len) in remaining {
                                self.driver
                                    .check("cuMemUnmap(cleanup)", (self.driver.unmap)(addr, len))?;
                            }
                        }
                        if self.weights_va != 0 {
                            self.driver.check(
                                "cuMemAddressFree(cleanup)",
                                (self.driver.release_address)(self.weights_va, self.weights_bytes),
                            )?;
                            self.weights_va = 0;
                        }
                    }
                    if !self.graph_exec.is_null() {
                        self.driver.check(
                            "cuGraphExecDestroy(cleanup)",
                            (self.driver.executable_destroy)(self.graph_exec),
                        )?;
                        self.graph_exec = null_mut();
                    }
                    if !self.stream.is_null() {
                        self.driver.check(
                            "cuStreamDestroy(cleanup)",
                            (self.driver.stream_destroy)(self.stream),
                        )?;
                        self.stream = null_mut();
                    }
                    if !self.context.is_null() {
                        self.driver.check(
                            "cuCtxDestroy(cleanup)",
                            (self.driver.context_destroy)(self.context),
                        )?;
                        self.context = null_mut();
                    }
                }
                Ok(())
            }
        }

        impl Drop for CudaSleepTestGuard {
            fn drop(&mut self) {
                if self.checked {
                    return;
                }
                let _ = self.cleanup_checked();
            }
        }

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut stream = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
            driver
                .check("cuStreamCreate", (driver.stream_create)(&mut stream, 0))
                .unwrap();
        }
        let mut guard = CudaSleepTestGuard {
            driver: Arc::clone(&driver),
            context,
            stream,
            graph_exec: null_mut(),
            vmm: None,
            weights_va: 0,
            weights_bytes: 0,
            checked: false,
        };

        let integrated = integrated_attr != 0;
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let access = Access {
            location: Location { kind: 1, device },
            flags: 3,
        };
        let mut weights_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut weights_va, weights_bytes, gran, 0, 0),
                )
                .unwrap();
            guard.weights_va = weights_va;
            guard.weights_bytes = weights_bytes;
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, weights_bytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(weights_va, weights_bytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap", mapped).unwrap();
            driver
                .check(
                    "cuMemSetAccess",
                    (driver.access)(weights_va, weights_bytes, &access, 1),
                )
                .unwrap();
        }

        // Capture a real CUDA graph executable targeting the tail of the fixed-VA allocation
        // BEFORE sleep so post-wake replay proves zero-recapture execution at the same VA.
        let marker_va = weights_va + (weights_bytes - 4096) as u64;
        unsafe {
            let mut graph = null_mut();
            driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0)).unwrap();
            let mut node = null_mut();
            let params = MemsetParams {
                destination: marker_va,
                pitch: 4096,
                value: 0x5A,
                element_size: 1,
                width: 4096,
                height: 1,
            };
            driver
                .check(
                    "cuGraphAddMemsetNode",
                    (driver.graph_memset)(&mut node, graph, std::ptr::null(), 0, &params, context),
                )
                .unwrap();
            let mut exec = null_mut();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut exec, graph, 0),
                )
                .unwrap();
            let _ = (driver.graph_destroy)(graph);
            guard.graph_exec = exec;
        }

        let expected_weights: Vec<u8> = (0..weights_bytes)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(weights_va, expected_weights.as_ptr().cast(), weights_bytes),
                )
                .unwrap();
        }

        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".to_owned(), weights_va);
        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".to_owned(), vec![(weights_va, weights_bytes)]);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: weights_va,
                nbytes: weights_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            sleeping_level: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            tuning_backups: Vec::new(),
        }));
        guard.vmm = Some(Arc::clone(&vmm));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let exec_manifest = manifest.clone();
        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                Ok(MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                ))
            },
        )
        .unwrap();
        runtime.attach_sleep_controller(controller);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let run_one = |seed: u64| {
            let mut gens = runtime
                .generate(vec![DiffusionRequest {
                    prompt_tokens: vec![1, 2, 3],
                    prompt_positions: Vec::new(),
                    vision_token_indices: Vec::new(),
                    vision_images: Vec::new(),
                    resolution_index: 0,
                    total_steps: 2,
                    seed,
                    core_parameters: BTreeMap::new(),
                }])
                .unwrap();
            rt.block_on(async {
                while let Some(ev) = gens[0].events.recv().await {
                    if let DiffusionEvent::Completed(img) = ev {
                        return img.bytes;
                    }
                }
                panic!("expected completed diffusion image");
            })
        };

        assert_eq!(run_one(7), vec![7u8; 16 * 16 * 3]);

        if integrated {
            let err = runtime
                .sleep(SleepLevel::Level1, std::time::Duration::from_secs(5))
                .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        } else {
            let sleep_report = runtime
                .sleep(SleepLevel::Level1, std::time::Duration::from_secs(5))
                .unwrap();
            assert_eq!(sleep_report.level, 1);
            assert_eq!(sleep_report.reclaimed_bytes, weights_bytes as u64);
            assert_eq!(sleep_report.host_backup_bytes, weights_bytes as u64);
            assert!(runtime.sleep_status().is_sleeping);

            let wake_report = runtime.wake_up().unwrap();
            assert_eq!(wake_report.restored_bytes, weights_bytes as u64);
            assert!(!runtime.sleep_status().is_sleeping);

            // Verify Level 1 host backup restored the exact fixed-VA weight bytes.
            let mut actual_weights = vec![0u8; weights_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(
                            actual_weights.as_mut_ptr().cast(),
                            weights_va,
                            weights_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(actual_weights, expected_weights);

            // Replay the EXACT pre-sleep CUDA graph executable without recapturing and verify
            // it writes 0x5A into the remapped fixed-VA tail.
            let mut marker_readback = vec![0u8; 4096];
            unsafe {
                driver
                    .check(
                        "cuGraphLaunch(post-wake)",
                        (driver.graph_launch)(guard.graph_exec, stream),
                    )
                    .unwrap();
                driver
                    .check("cuStreamSynchronize(post-wake)", (driver.stream_sync)(stream))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(marker)",
                        (driver.download)(marker_readback.as_mut_ptr().cast(), marker_va, 4096),
                    )
                    .unwrap();
            }
            assert_eq!(marker_readback, vec![0x5Au8; 4096]);
            assert_eq!(run_one(9), vec![9u8; 16 * 16 * 3]);
        }

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        guard.cleanup_checked().unwrap();
    }
}
