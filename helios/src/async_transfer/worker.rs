/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runtime worker thread, pinned host byte pool, Copy Engine stream, and bounded shutdown drain
//! for `AsyncTransfer`.

use std::{
    collections::VecDeque,
    ptr::null_mut,
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::{
    Error, ExecutionError, Result,
    cuda::{BATCH_BYTES, BATCH_ENTRIES, CopyAttributes, MemcpyBatch, SOURCE_ORDER_STREAM},
    runtime_core::driver::{
        CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, CU_MEMHOSTREGISTER_PORTABLE,
        CU_STREAM_NON_BLOCKING, CU_STREAM_WRITE_VALUE_DEFAULT, CUDA_ERROR_NOT_READY,
        CUDA_ERROR_OUT_OF_MEMORY, Driver, Handle,
    },
};

use super::{
    io_backend::{IoBackend, IoCompletion},
    ring::{
        ABI_VERSION, COMMAND_BYTES, COMPLETION_ERROR_BIT, ChannelState, ControlHeader, ErrorCode,
        ExtentEntry, FLAG_DEVICE_COMPLETIONS, FLAG_STREAM_WRITE_VALUE64, HEADER_BYTES, Priority,
        TransferCommand, ValidatedCommand, completion_error_sentinel, host_completions_offset,
        required_control_bytes, validate_command,
    },
    scheduler::{CompletionNotice, InflightDma, OpId, TransferScheduler},
};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const DRAIN_NONE: u8 = 0;
const DRAIN_PAUSE: u8 = 1;
const DRAIN_STOP: u8 = 2;
const ACTIVE_SPIN_WINDOW: Duration = Duration::from_millis(50);
const BUSY_SPIN_LIMIT: u32 = 512;
const IDLE_SPIN_LIMIT: u32 = 4096;
const BUSY_PARK_INTERVAL: Duration = Duration::from_micros(50);
const IDLE_PARK_INTERVAL: Duration = Duration::from_micros(200);
const DEFAULT_MAX_TOTAL_IO: usize = 16;
const DEFAULT_MAX_BG_IO: usize = 4;
const DEFAULT_MAX_TOTAL_DMA: usize = 16;
const DEFAULT_MAX_BG_DMA: usize = 4;
const DEFAULT_MAX_D2H: usize = 2;
const DEFAULT_BOUNCE_SLOTS: usize = 16;
const MAX_BOUNCE_SLOTS: usize = 32;
pub(crate) const MAX_BOUNCE_SLOT_BYTES: u64 = 32 << 20;
/// Maximum pinned host bounce buffer registered by one channel (`DEFAULT_BOUNCE_SLOTS * MAX_BOUNCE_SLOT_BYTES`).
pub(crate) const MAX_BOUNCE_POOL_BYTES: u64 = (DEFAULT_BOUNCE_SLOTS as u64) * MAX_BOUNCE_SLOT_BYTES;
/// Total host RAM threshold below which one channel's pinned bounce pool is capped to
/// [`LOW_RAM_MAX_BOUNCE_POOL_BYTES`] instead of [`MAX_BOUNCE_POOL_BYTES`].
pub(crate) const LOW_RAM_THRESHOLD_BYTES: u64 = 16 << 30;
/// Maximum pinned host bounce buffer registered by one channel on hosts with less than
/// [`LOW_RAM_THRESHOLD_BYTES`] total RAM.
pub(crate) const LOW_RAM_MAX_BOUNCE_POOL_BYTES: u64 = 64 << 20;

static NEXT_WORKER_ORDINAL: AtomicUsize = AtomicUsize::new(0);

/// Effective total host RAM in bytes for bounce-pool and host-pool sizing, clamped to active
/// Linux cgroup v1 and v2 memory limits when present and cached for the lifetime of the process.
///
/// Both cache-sizing reservation (`runtime_core::memory`) and channel allocation
/// (`AsyncTransferRuntime::new`) call this helper so the reserved bounce ceiling and allocated
/// bounce geometry agree on the 16 GiB threshold.
pub(crate) fn total_host_ram_bytes() -> u64 {
    static TOTAL_HOST_RAM: OnceLock<u64> = OnceLock::new();
    *TOTAL_HOST_RAM.get_or_init(|| crate::os::total_host_memory().unwrap_or(0))
}

/// Effective bounce-pool byte cap for a host with `total_host_ram` bytes of RAM.
/// Hosts with fewer than 16 GiB of RAM cap the bounce pool to
/// [`LOW_RAM_MAX_BOUNCE_POOL_BYTES`] (64 MiB); hosts at or above the threshold (or with unknown
/// `0` total RAM) use [`MAX_BOUNCE_POOL_BYTES`] (512 MiB).
pub(crate) fn effective_max_bounce_pool_bytes(total_host_ram: u64) -> u64 {
    if total_host_ram > 0 && total_host_ram < LOW_RAM_THRESHOLD_BYTES {
        LOW_RAM_MAX_BOUNCE_POOL_BYTES
    } else {
        MAX_BOUNCE_POOL_BYTES
    }
}

/// Upper bound on pinned bounce bytes registered by one channel with the given direct-I/O
/// alignment on a host with `total_host_ram` bytes of RAM. Returns `0` when `alignment` is not a
/// positive power of two or exceeds the effective slot ceiling, because bounce staging is disabled.
pub(crate) fn max_bounce_pool_bytes_for_host(alignment: u32, total_host_ram: u64) -> u64 {
    let align = u64::from(alignment);
    let pool_cap = effective_max_bounce_pool_bytes(total_host_ram);
    let slot_cap = MAX_BOUNCE_SLOT_BYTES.min(pool_cap);
    if align == 0 || !align.is_power_of_two() || align > slot_cap {
        return 0;
    }
    pool_cap
}

/// Compute `(bounce_slots, bounce_slot_bytes)` for a channel's maximum extent size, direct-I/O
/// alignment, and total host RAM.
///
/// Rounds `max_extent_bytes` up to `alignment` before applying the slot ceiling; if the aligned
/// slot exceeds [`MAX_BOUNCE_SLOT_BYTES`] or the host's effective bounce-pool cap, bounce staging
/// is disabled (`(0, 0)`) so `slots * slot_bytes <= max_bounce_pool_bytes_for_host(...)` holds.
pub(crate) fn bounce_pool_geometry_for_host(
    max_extent_bytes: u64,
    alignment: u32,
    total_host_ram: u64,
) -> (usize, u64) {
    let align = u64::from(alignment);
    let pool_cap = effective_max_bounce_pool_bytes(total_host_ram);
    let slot_cap = MAX_BOUNCE_SLOT_BYTES.min(pool_cap);
    if max_extent_bytes == 0 || align == 0 || !align.is_power_of_two() || align > slot_cap {
        return (0, 0);
    }
    let Some(slot_bytes) = max_extent_bytes.checked_next_multiple_of(align) else {
        return (0, 0);
    };
    if slot_bytes > slot_cap {
        return (0, 0);
    }
    let min_slots = if pool_cap < MAX_BOUNCE_POOL_BYTES {
        1u64
    } else {
        DEFAULT_BOUNCE_SLOTS as u64
    };
    let slots = (pool_cap / slot_bytes).clamp(min_slots, MAX_BOUNCE_SLOTS as u64) as usize;
    (slots, slot_bytes)
}

/// Immutable configuration passed to [`AsyncTransferRuntime::new`].
#[derive(Clone, Debug)]
pub struct ChannelConfig {
    pub name: String,
    pub rank: usize,
    pub device_pool_base: u64,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub control_address: usize,
    pub control_bytes: usize,
    pub device_completions_base: u64,
    pub completion_slots: u32,
    pub ring_capacity: u32,
    pub alignment: u32,
    pub extents: Vec<ExtentEntry>,
}

/// Lock-free telemetry snapshot from one `AsyncTransfer` channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncTransferSnapshot {
    pub name: String,
    pub rank: usize,
    pub state: ChannelState,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub extent_count: u32,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
    pub last_error: u32,
}

/// Page-aligned, CUDA-pinned host memory region owned by [`AsyncTransferRuntime`].
struct PinnedHostRegion {
    ptr: *mut u8,
    nbytes: usize,
    cuda_registered: bool,
}

// SAFETY: Ownership transfers only to the channel owner / worker and is released after drain.
unsafe impl Send for PinnedHostRegion {}
unsafe impl Sync for PinnedHostRegion {}

/// Only physical allocation and registration OOMs can be resolved by shrinking the pool.
struct PinFailure {
    error: Error,
    out_of_memory: bool,
}

impl PinFailure {
    fn mapping(bytes: usize, err: std::io::Error) -> Self {
        let out_of_memory = err.kind() == std::io::ErrorKind::OutOfMemory;
        #[cfg(windows)]
        let out_of_memory = out_of_memory
            || matches!(
                err.raw_os_error().map(|n| n as u32),
                Some(
                    windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY
                        | windows_sys::Win32::Foundation::ERROR_OUTOFMEMORY
                        | windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT
                        | windows_sys::Win32::Foundation::ERROR_NO_SYSTEM_RESOURCES
                        | windows_sys::Win32::Foundation::ERROR_WORKING_SET_QUOTA
                )
            );
        Self {
            error: format!("map {bytes} bytes for async transfer host pool failed: {err}").into(),
            out_of_memory,
        }
    }
}

const POOL_ALIGNMENT: u64 = 2 << 20;

fn register_host_pool<T>(
    initial: u64,
    automatic: bool,
    windows: bool,
    mut allocate: impl FnMut(u64) -> std::result::Result<T, PinFailure>,
) -> Result<(T, u64)> {
    let mut bytes = initial;
    // At most sixteen decrements even when the entire WDDM estimate is unavailable.
    let decrement = initial
        .div_ceil(16)
        .max(256 << 20)
        .next_multiple_of(POOL_ALIGNMENT);
    loop {
        match allocate(bytes) {
            Ok(pool) => return Ok((pool, bytes)),
            Err(failure) if automatic && failure.out_of_memory && bytes > 0 => {
                bytes = if windows {
                    bytes.saturating_sub(decrement)
                } else {
                    bytes / 2
                } & !(POOL_ALIGNMENT - 1);
            }
            Err(failure) => return Err(failure.error),
        }
    }
}

impl PinnedHostRegion {
    unsafe fn allocate(
        driver: &Driver,
        context: Handle,
        nbytes: usize,
    ) -> std::result::Result<Self, PinFailure> {
        if nbytes == 0 {
            return Ok(Self {
                ptr: null_mut(),
                nbytes: 0,
                cuda_registered: false,
            });
        }
        let address =
            crate::os::map_host(nbytes).map_err(|err| PinFailure::mapping(nbytes, err))?;
        let ptr = address as *mut u8;
        let mut region = Self {
            ptr,
            nbytes,
            cuda_registered: false,
        };
        // Register with CUDA for full-speed Copy Engine DMA over PCIe.
        unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            if let Err(err) = driver.check("cuCtxSetCurrent", (driver.context_set)(context)) {
                region.release_unregistered();
                return Err(PinFailure {
                    error: err,
                    out_of_memory: false,
                });
            }
            let status = (driver.host_register)(ptr.cast(), nbytes, CU_MEMHOSTREGISTER_PORTABLE);
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            if let Err(err) = driver.check("cuMemHostRegister_v2(host_pool)", status) {
                region.release_unregistered();
                return Err(PinFailure {
                    error: err,
                    out_of_memory: status == CUDA_ERROR_OUT_OF_MEMORY,
                });
            }
        }
        region.cuda_registered = true;
        Ok(region)
    }

    unsafe fn release_unregistered(&mut self) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        unsafe {
            crate::os::unmap_host(self.ptr as usize, self.nbytes);
        }
        self.ptr = null_mut();
        self.nbytes = 0;
    }

    unsafe fn release(&mut self, driver: &Driver, context: Handle) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        if self.cuda_registered {
            unsafe {
                let mut prev = null_mut();
                let had_prev = (driver.context_get)(&mut prev) == 0;
                if (driver.context_set)(context) == 0 {
                    let _ = (driver.host_unregister)(self.ptr.cast());
                }
                if had_prev && prev != context {
                    let _ = (driver.context_set)(prev);
                }
            }
            self.cuda_registered = false;
        }
        unsafe { self.release_unregistered() };
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ControlCounters {
    submitted_cmds: u64,
    completed_cmds: u64,
    canceled_cmds: u64,
    rejected_cmds: u64,
    bytes_disk_to_host: u64,
    bytes_host_to_dev: u64,
    bytes_disk_to_dev: u64,
    last_error: u32,
}

#[derive(Clone, Copy, Debug)]
enum ControlAccess {
    Live,
    Invalidated(ControlCounters),
}

unsafe fn read_control_counters(control_address: usize) -> ControlCounters {
    // SAFETY: Caller holds a shared read or exclusive write lock proving `control_address` is live.
    let header = unsafe { &*(control_address as *const ControlHeader) };
    ControlCounters {
        submitted_cmds: header.submitted_cmds.load(Ordering::Relaxed),
        completed_cmds: header.completed_cmds.load(Ordering::Relaxed),
        canceled_cmds: header.canceled_cmds.load(Ordering::Relaxed),
        rejected_cmds: header.rejected_cmds.load(Ordering::Relaxed),
        bytes_disk_to_host: header.bytes_disk_to_host.load(Ordering::Relaxed),
        bytes_host_to_dev: header.bytes_host_to_dev.load(Ordering::Relaxed),
        bytes_disk_to_dev: header.bytes_disk_to_dev.load(Ordering::Relaxed),
        last_error: header.last_error.load(Ordering::Relaxed),
    }
}

/// Lifetime guard around the mapped-host `ControlHeader` so teardown drains active telemetry
/// readers and captures final counters before `MappedHost` allocations unmap.
struct ControlRegionGuard {
    address: usize,
    access: RwLock<ControlAccess>,
}

impl ControlRegionGuard {
    fn new(address: usize) -> Self {
        Self {
            address,
            access: RwLock::new(ControlAccess::Live),
        }
    }

    fn is_live(&self) -> bool {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        matches!(*guard, ControlAccess::Live)
    }

    fn read_counters(&self) -> ControlCounters {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        match *guard {
            ControlAccess::Live => unsafe { read_control_counters(self.address) },
            ControlAccess::Invalidated(cached) => cached,
        }
    }

    fn store_worker_state(&self, state: ChannelState) {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if matches!(*guard, ControlAccess::Live) {
            // SAFETY: Holding the shared read guard prevents teardown from unmapping `address`.
            unsafe {
                let header = &*(self.address as *const ControlHeader);
                header.worker_state.store(state as u32, Ordering::Release);
            }
        }
    }

    fn reset_ring_and_completions(
        &self,
        control_bytes: usize,
        ring_capacity: u32,
        completion_slots: u32,
    ) -> Result<()> {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if !matches!(*guard, ControlAccess::Live) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer control region has been invalidated",
            ));
        }
        let Some(host_comp_offset) = host_completions_offset(ring_capacity) else {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer host completion table offset overflow",
            ));
        };
        let Some(required) = required_control_bytes(ring_capacity, completion_slots) else {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer control region size overflow",
            ));
        };
        if (control_bytes as u64) < required {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer control region is smaller than ring and completion geometry",
            ));
        }
        let ring_bytes = (ring_capacity as usize)
            .checked_mul(COMMAND_BYTES)
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    "async transfer command ring byte size overflow",
                )
            })?;
        // SAFETY: Holding the shared read guard guarantees `self.address..+control_bytes` stays
        // mapped, and the caller holds `AsyncTransferRuntime.inner` while in `ChannelState::Idle`
        // with no live worker thread or active GPU graphs accessing the ring. Cache line 0
        // (startup geometry) and cumulative cache-line-3 lifetime counters stay untouched while
        // resetting the `active_inflight` gauge.
        unsafe {
            std::ptr::write_bytes((self.address + HEADER_BYTES) as *mut u8, 0, ring_bytes);
            let host_comp_base = (self.address + host_comp_offset as usize) as *const AtomicU64;
            for slot in 0..completion_slots as usize {
                (&*host_comp_base.add(slot)).store(0, Ordering::Release);
            }
            let header = &*(self.address as *const ControlHeader);
            header.cmd_tail.store(0, Ordering::Release);
            header.active_epoch.store(0, Ordering::Release);
            header.cmd_head.store(0, Ordering::Release);
            header.active_inflight.store(0, Ordering::Release);
        }
        Ok(())
    }

    fn invalidate(&self) {
        let mut guard = self
            .access
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        if matches!(*guard, ControlAccess::Live) {
            // SAFETY: Called before `MappedHost` unmap while holding the exclusive write guard.
            let cached = unsafe { read_control_counters(self.address) };
            *guard = ControlAccess::Invalidated(cached);
        }
    }
}

/// Monotonically advance one mapped-host 64-bit completion word so a deferred DMA host mirror
/// cannot regress a reused slot backwards and a fault sentinel (`COMPLETION_ERROR_BIT`) stays sticky.
#[inline]
fn update_host_completion(slot: &AtomicU64, value: u64) {
    slot.fetch_max(value, Ordering::AcqRel);
}

enum EventCompletionAction {
    None,
    HostOnly(u32, u64),
    HostAndDevice(u32, u64),
}

impl EventCompletionAction {
    fn host_mirror_on_drain(self, hardware_signaled: bool) -> Option<(u32, u64)> {
        match self {
            Self::HostOnly(slot, val) if hardware_signaled => Some((slot, val)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FaultedStreamKind {
    H2d,
    D2h,
}

struct BatchH2dOp {
    dma: InflightDma,
    src_host: *const std::ffi::c_void,
    src_gpu: u64,
    dst_addr: u64,
}

struct PendingDmaOp {
    op_id: OpId,
    completion_slot: Option<u32>,
    failed: bool,
    hardware_signaled: bool,
    completion_action: EventCompletionAction,
}

struct PendingEventDma {
    event: Handle,
    first: PendingDmaOp,
    extra: Vec<PendingDmaOp>,
}

impl PendingEventDma {
    fn single(event: Handle, op: PendingDmaOp) -> Self {
        Self {
            event,
            first: op,
            extra: Vec::new(),
        }
    }

    fn batch(event: Handle, mut ops: impl Iterator<Item = PendingDmaOp>) -> Self {
        Self {
            event,
            first: ops.next().expect("DMA batch must contain at least one op"),
            extra: ops.collect(),
        }
    }

    fn has_completion_slot(&self, slot: u32) -> bool {
        self.first.completion_slot == Some(slot)
            || self.extra.iter().any(|op| op.completion_slot == Some(slot))
    }

    fn into_ops(self) -> impl Iterator<Item = PendingDmaOp> {
        std::iter::once(self.first).chain(self.extra)
    }
}

struct UntrackedFaultedDma {
    op_id: OpId,
    kind: FaultedStreamKind,
    pending_notice: Option<CompletionNotice>,
    hardware_signaled: bool,
    host_mirror_on_drain: Option<(u32, u64)>,
}

enum WorkerExit {
    StartupFailed(Box<dyn IoBackend>),
    Drained(bool, Option<Box<dyn IoBackend>>),
}

struct WorkerStateInner {
    state: ChannelState,
    drain_mode: Arc<AtomicU8>,
    join_handle: Option<JoinHandle<WorkerExit>>,
    io_backend: Option<Box<dyn IoBackend>>,
    copy_stream: Handle,
    d2h_stream: Handle,
    host_pool: PinnedHostRegion,
    bounce_pool: PinnedHostRegion,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    released: bool,
}

// SAFETY: Access to CUDA handles and worker thread handle is serialized by `AsyncTransferRuntime`'s mutex.
unsafe impl Send for WorkerStateInner {}

/// Thread-safe runtime owner for one stateless `AsyncTransfer` channel.
pub struct AsyncTransferRuntime {
    config: ChannelConfig,
    cuda: WorkerCudaOps,
    driver: Option<Arc<Driver>>,
    context: Handle,
    atomic_state: Arc<AtomicU32>,
    fatal_error: Arc<AtomicU32>,
    control: ControlRegionGuard,
    inner: Mutex<WorkerStateInner>,
}

// SAFETY: State transitions are serialized by `self.inner`; telemetry reads use atomics.
unsafe impl Send for AsyncTransferRuntime {}
unsafe impl Sync for AsyncTransferRuntime {}

impl AsyncTransferRuntime {
    /// Allocate pinned host and bounce pools, create the non-blocking Copy Engine stream,
    /// populate the mapped-host startup geometry header, and prepare the channel in `Idle`.
    ///
    /// # Safety
    /// `config.control_address..control_address + control_bytes` must be live mapped-host
    /// storage and `config.device_pool_base..+device_pool_bytes` must be mapped in `context`.
    pub unsafe fn new(
        config: ChannelConfig,
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        io_backend: Box<dyn IoBackend>,
    ) -> Result<Arc<Self>> {
        unsafe { Self::prepare(config, driver, context, device, io_backend, false) }
    }

    /// Prepare a channel, allowing a smaller pinned pool only when the caller selected auto sizing.
    /// The context and mapped storage must satisfy the same requirements as `new`.
    pub(crate) unsafe fn prepare(
        mut config: ChannelConfig,
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        io_backend: Box<dyn IoBackend>,
        automatic: bool,
    ) -> Result<Arc<Self>> {
        // Query v2 64-bit stream memory op capability (attribute 122, NOT deprecated _V1).
        let use_write_value64 = unsafe {
            let mut cap = 0i32;
            let ok = (driver.device_attribute)(
                &mut cap,
                CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
                device,
            ) == 0;
            ok && cap != 0 && driver.stream_write_value64.is_some()
        };

        usize::try_from(config.host_pool_bytes)
            .map_err(|_| Error::execution(ExecutionError::Manifest, "host pool exceeds usize"))?;
        let total_host_ram = total_host_ram_bytes();
        let max_extent = config.extents.iter().map(|e| e.nbytes).max().unwrap_or(0);
        let (bounce_slots, bounce_slot_bytes) =
            bounce_pool_geometry_for_host(max_extent, config.alignment, total_host_ram);
        let bounce_total = usize::try_from(bounce_slot_bytes.saturating_mul(bounce_slots as u64))
            .map_err(|_| Error::execution(ExecutionError::Manifest, "bounce pool exceeds usize"))?;
        // Mandatory disk staging must fit even if the optional host pool shrinks to zero.
        let mut bounce_pool = unsafe { PinnedHostRegion::allocate(&driver, context, bounce_total) }
            .map_err(|failure| {
                let detail = format!(
                    "allocate {bounce_total} bytes of pinned transfer staging: {}",
                    failure.error
                );
                Error::Execution(ExecutionError::State(crate::Failure::caused_by(
                    detail,
                    failure.error,
                )))
            })?;
        let pool = register_host_pool(config.host_pool_bytes, automatic, cfg!(windows), |bytes| {
            let attempt = unsafe { PinnedHostRegion::allocate(&driver, context, bytes as usize) };
            #[cfg(windows)]
            {
                let size_mib = bytes >> 20;
                match &attempt {
                    Ok(_) if bytes == 0 => eprintln!(
                        "GPU {device} {}: 0 MiB host pool (disk offload)",
                        config.name
                    ),
                    Ok(_) => eprintln!(
                        "GPU {device} {}: pinned {size_mib} MiB host pool",
                        config.name
                    ),
                    Err(failure) => eprintln!(
                        "GPU {device} {}: {size_mib} MiB host pool failed: {}",
                        config.name, failure.error
                    ),
                }
            }
            attempt
        });
        let (host_pool, registered) = match pool {
            Ok(pool) => pool,
            Err(err) => {
                unsafe { bounce_pool.release(&driver, context) };
                return Err(err);
            }
        };
        config.host_pool_bytes = registered;

        let mut cuda = WorkerCudaOps::from_driver(&driver);
        let mut copy_stream = null_mut();
        let mut d2h_stream = null_mut();
        let stream_result = unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            let res = driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .and_then(|()| {
                    let mut least_prio: std::ffi::c_int = 0;
                    let mut greatest_prio: std::ffi::c_int = 0;
                    let has_prio = (driver.ctx_get_stream_priority_range)(
                        &mut least_prio,
                        &mut greatest_prio,
                    ) == 0
                        && greatest_prio < least_prio;
                    let make_stream = |out: &mut Handle, high: bool| -> Result<()> {
                        let status = if has_prio {
                            let prio = if high { greatest_prio } else { least_prio };
                            (driver.stream_create_with_priority)(out, CU_STREAM_NON_BLOCKING, prio)
                        } else {
                            (driver.stream_create)(out, CU_STREAM_NON_BLOCKING)
                        };
                        driver.check("cuStreamCreate(async_transfer)", status)
                    };
                    // Use a single H2D stream (`copy_stream`) for both Demand and background H2D
                    // transfers alongside a dedicated `d2h_stream` for full-duplex D2H: on SM120
                    // (Blackwell) with concurrent green-context compute graphs polling
                    // `device_completions`, overlapping `cuMemcpyHtoDAsync_v2` +
                    // `cuStreamWriteValue64_v2` across two H2D streams deterministically deadlocks
                    // `copy_stream` at `CUDA_ERROR_NOT_READY`, while `TransferScheduler` already
                    // yields background H2D whenever `dem_dma_inflight() > 0`.
                    make_stream(&mut copy_stream, true)?;
                    // R580 can fault on batched copies into VMM on a Green Context stream.
                    // Require a confirmed non-green stream while its owning context is current.
                    cuda.memcpy_batch = cuda.memcpy_batch.filter(|_| {
                        let mut green = null_mut();
                        driver.stream_get_green_ctx.is_some_and(|query| {
                            query(copy_stream, &mut green) == 0 && green.is_null()
                        })
                    });
                    make_stream(&mut d2h_stream, false)
                });
            if res.is_err() {
                for s in [&mut copy_stream, &mut d2h_stream] {
                    if !s.is_null() {
                        let _ = (driver.stream_destroy)(*s);
                        *s = null_mut();
                    }
                }
            }
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            res
        };
        if let Err(err) = stream_result {
            let mut hp = host_pool;
            let mut bp = bounce_pool;
            unsafe {
                bp.release(&driver, context);
                hp.release(&driver, context);
            }
            return Err(err);
        }

        // Zero control region and publish immutable startup geometry BEFORE tuning graphs launch.
        unsafe {
            std::ptr::write_bytes(config.control_address as *mut u8, 0, config.control_bytes);
            let header = &mut *(config.control_address as *mut ControlHeader);
            let mut flags = 0u32;
            if config.device_completions_base != 0 {
                flags |= FLAG_DEVICE_COMPLETIONS;
            }
            if use_write_value64 {
                flags |= FLAG_STREAM_WRITE_VALUE64;
            }
            header.abi_version = ABI_VERSION;
            header.flags = flags;
            header.ring_capacity = config.ring_capacity;
            header.completion_slots = config.completion_slots;
            header.extent_count = config.extents.len() as u32;
            header.alignment = config.alignment;
            header.device_pool_base = config.device_pool_base;
            header.device_pool_bytes = config.device_pool_bytes;
            header.host_pool_bytes = config.host_pool_bytes;
            header.device_completions_base = config.device_completions_base;
            header
                .worker_state
                .store(ChannelState::Idle as u32, Ordering::Release);
        }

        let control = ControlRegionGuard::new(config.control_address);
        Ok(Arc::new(Self {
            config,
            cuda,
            driver: Some(driver),
            context,
            atomic_state: Arc::new(AtomicU32::new(ChannelState::Idle as u32)),
            fatal_error: Arc::new(AtomicU32::new(ErrorCode::Ok as u32)),
            control,
            inner: Mutex::new(WorkerStateInner {
                state: ChannelState::Idle,
                drain_mode: Arc::new(AtomicU8::new(DRAIN_NONE)),
                join_handle: None,
                io_backend: Some(io_backend),
                copy_stream,
                d2h_stream,
                host_pool,
                bounce_pool,
                bounce_slot_bytes,
                bounce_slots,
                use_write_value64,
                released: false,
            }),
        }))
    }

    pub fn name(&self) -> &str {
        &self.config.name
    }

    pub fn rank(&self) -> usize {
        self.config.rank
    }

    pub fn state(&self) -> ChannelState {
        ChannelState::from_u32(self.atomic_state.load(Ordering::Acquire))
    }

    /// First fatal runtime transfer fault (`IoFailure`, `CudaFailure`, or `RingOverrun`) latched
    /// by this channel, or `None` while the channel has suffered no fatal fault.
    pub fn fatal_error(&self) -> Option<ErrorCode> {
        let raw = self.fatal_error.load(Ordering::Acquire);
        ErrorCode::from_u32(raw).filter(|code| code.is_fatal_transfer_fault())
    }

    pub fn host_pool_bytes(&self) -> u64 {
        self.config.host_pool_bytes
    }

    pub fn device_pool_bytes(&self) -> u64 {
        self.config.device_pool_bytes
    }

    /// Device virtual address and byte length of VRAM completion slots, if configured.
    pub fn device_completions_span(&self) -> Option<(u64, usize)> {
        if self.config.device_completions_base == 0 || self.config.completion_slots == 0 {
            return None;
        }
        let nbytes =
            (self.config.completion_slots as usize).checked_mul(std::mem::size_of::<u64>())?;
        Some((self.config.device_completions_base, nbytes))
    }

    /// Reset command-ring indices, cancellation epoch, ring slots, and host completion words while
    /// paused in `ChannelState::Idle` so a woken channel starts from clean zeroed state while
    /// preserving startup geometry and lifetime telemetry counters.
    pub fn reset_control_for_wake(&self) -> Result<()> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(code) = self.fatal_error() {
            return Err(Error::execution(
                ExecutionError::Worker,
                format!(
                    "async transfer channel {:?} faulted with {code:?}",
                    self.config.name
                ),
            ));
        }
        if inner.state != ChannelState::Idle {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!(
                    "cannot reset async transfer channel {:?} while in state {:?}",
                    self.config.name, inner.state
                ),
            ));
        }
        self.control.reset_ring_and_completions(
            self.config.control_bytes,
            self.config.ring_capacity,
            self.config.completion_slots,
        )
    }

    /// Drain active control-header readers, capture final telemetry counters, and prevent
    /// future dereferences of `control_address` before mapped-host allocations unmap.
    pub fn invalidate_control(&self) {
        self.control.invalidate();
    }

    /// Start the background host polling & transfer thread (`Idle -> Running`).
    ///
    /// Blocks until the worker thread has bound its CUDA context, created its completion events,
    /// and published `ChannelState::Running` into `ControlHeader::worker_state`, propagating any
    /// worker initialization error without transitioning out of `Idle`. Idempotent when `Running`.
    pub fn start(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(code) = self.fatal_error() {
            return Err(Error::execution(
                ExecutionError::Worker,
                format!(
                    "async transfer channel {:?} faulted with {code:?}",
                    self.config.name
                ),
            ));
        }
        let live_state = match inner.state {
            ChannelState::Running => self.state(),
            other => other,
        };
        match live_state {
            ChannelState::Running => return Ok(()),
            ChannelState::Idle => {}
            ChannelState::Draining => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel is draining",
                ));
            }
            ChannelState::Stopped => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel has already been stopped",
                ));
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
        }
        if !self.control.is_live() {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer control region has been invalidated",
            ));
        }

        let io_backend = inner.io_backend.take().ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "async transfer I/O backend missing",
            )
        })?;
        inner.drain_mode.store(DRAIN_NONE, Ordering::Release);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);

        let args = WorkerThreadArgs {
            config: self.config.clone(),
            cuda: self.cuda,
            driver: self.driver.clone(),
            context: self.context as usize,
            copy_stream: inner.copy_stream as usize,
            d2h_stream: inner.d2h_stream as usize,
            host_pool_ptr: inner.host_pool.ptr as usize,
            host_pool_len: inner.host_pool.nbytes,
            bounce_pool_ptr: inner.bounce_pool.ptr as usize,
            bounce_pool_len: inner.bounce_pool.nbytes,
            bounce_slot_bytes: inner.bounce_slot_bytes,
            bounce_slots: inner.bounce_slots,
            use_write_value64: inner.use_write_value64,
            drain_mode: inner.drain_mode.clone(),
            atomic_state: self.atomic_state.clone(),
            fatal_error: self.fatal_error.clone(),
            io_backend,
            ready_tx,
        };

        let thread_name = format!("flare-xfer-{}", self.config.name);
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || worker_main(args))
            .map_err(|e| {
                Error::execution(
                    ExecutionError::Manifest,
                    format!("spawn async transfer worker: {e}"),
                )
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => {
                inner.state = ChannelState::Running;
                inner.join_handle = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                if let Ok(WorkerExit::StartupFailed(backend)) = handle.join() {
                    inner.io_backend = Some(backend);
                }
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "async transfer worker {:?} exited before becoming ready",
                        self.config.name
                    ),
                ))
            }
        }
    }

    /// Pause the worker thread and drain all in-flight storage I/O and Copy Engine work while
    /// retaining CUDA streams, pinned host pools, and the I/O backend so `start()` can resume it.
    pub fn pause(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Idle => return Ok(()),
            ChannelState::Running => {}
            ChannelState::Draining => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel is already draining",
                ));
            }
            ChannelState::Stopped => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel has already been stopped",
                ));
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
        }

        inner.state = ChannelState::Draining;
        self.atomic_state
            .store(ChannelState::Draining as u32, Ordering::Release);
        inner.drain_mode.store(DRAIN_PAUSE, Ordering::Release);

        let (drained, returned_backend) = match inner.join_handle.take() {
            Some(handle) => match handle.join() {
                Ok(WorkerExit::Drained(ok, backend)) => (ok, backend),
                Ok(WorkerExit::StartupFailed(backend)) => (true, Some(backend)),
                Err(_) => (false, None),
            },
            None => (true, None),
        };

        if drained && let Some(backend) = returned_backend {
            if let Some(code) = self.fatal_error() {
                inner.state = ChannelState::Stopped;
                self.atomic_state
                    .store(ChannelState::Stopped as u32, Ordering::Release);
                self.control.store_worker_state(ChannelState::Stopped);
                drop(backend);
                return Err(Error::execution(
                    ExecutionError::Worker,
                    format!(
                        "async transfer channel {:?} faulted with {code:?} during pause",
                        self.config.name
                    ),
                ));
            }
            // `worker_main` already finalized `TransferScheduler::finish_pause` and published
            // `ChannelState::Idle` into `ControlHeader::worker_state` and `self.atomic_state`.
            inner.io_backend = Some(backend);
            inner.state = ChannelState::Idle;
            Ok(())
        } else {
            inner.state = ChannelState::FailedDrain;
            self.atomic_state
                .store(ChannelState::FailedDrain as u32, Ordering::Release);
            self.control.store_worker_state(ChannelState::FailedDrain);
            if let Some(driver) = self.driver.as_ref() {
                std::mem::forget(driver.clone());
            }
            Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "async transfer channel {:?} did not confirm hardware drain within {} ms",
                    self.config.name,
                    DRAIN_TIMEOUT.as_millis()
                ),
            ))
        }
    }

    /// Signal the worker to stop, drain all in-flight storage I/O and Copy Engine work within a
    /// bounded deadline, join the thread, and destroy the copy stream and pinned host pools.
    ///
    /// If drain fails or times out, transitions to `FailedDrain` and retains pinned host memory
    /// and CUDA handles until process exit so in-flight DMA/IO cannot hit unmapped pages.
    pub fn stop(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Idle => {
                inner.state = ChannelState::Stopped;
                self.atomic_state
                    .store(ChannelState::Stopped as u32, Ordering::Release);
                self.control.store_worker_state(ChannelState::Stopped);
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::Stopped => {
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
            ChannelState::Running | ChannelState::Draining => {}
        }

        inner.state = ChannelState::Draining;
        let _ = self.atomic_state.compare_exchange(
            ChannelState::Running as u32,
            ChannelState::Draining as u32,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        inner.drain_mode.store(DRAIN_STOP, Ordering::Release);

        let drained = match inner.join_handle.take() {
            Some(handle) => match handle.join() {
                Ok(WorkerExit::Drained(ok, _)) => ok,
                Ok(WorkerExit::StartupFailed(_)) => true,
                Err(_) => false,
            },
            None => true,
        };

        if drained {
            inner.state = ChannelState::Stopped;
            self.atomic_state
                .store(ChannelState::Stopped as u32, Ordering::Release);
            self.control.store_worker_state(ChannelState::Stopped);
            self.release_owned_resources_locked(&mut inner);
            Ok(())
        } else {
            inner.state = ChannelState::FailedDrain;
            self.atomic_state
                .store(ChannelState::FailedDrain as u32, Ordering::Release);
            self.control.store_worker_state(ChannelState::FailedDrain);
            // Retain driver and pinned memory until process termination so in-flight hardware
            // operations never access unmapped addresses.
            if let Some(driver) = self.driver.as_ref() {
                std::mem::forget(driver.clone());
            }
            Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "async transfer channel {:?} did not confirm hardware drain within {} ms",
                    self.config.name,
                    DRAIN_TIMEOUT.as_millis()
                ),
            ))
        }
    }

    fn release_owned_resources_locked(&self, inner: &mut WorkerStateInner) {
        if inner.released {
            return;
        }
        inner.released = true;
        inner.io_backend = None;
        if let Some(driver) = self.driver.as_ref() {
            unsafe {
                let mut prev = null_mut();
                let had_prev = (driver.context_get)(&mut prev) == 0;
                if (driver.context_set)(self.context) == 0 {
                    for s in [&mut inner.copy_stream, &mut inner.d2h_stream] {
                        if !s.is_null() {
                            let _ = (driver.stream_destroy)(*s);
                            *s = null_mut();
                        }
                    }
                }
                if had_prev && prev != self.context {
                    let _ = (driver.context_set)(prev);
                }
                inner.bounce_pool.release(driver, self.context);
                inner.host_pool.release(driver, self.context);
            }
        }
    }

    /// Telemetry read from the mapped-host control header, returning the captured final
    /// counters after [`Self::invalidate_control`] prevents post-unmap dereferences.
    pub fn snapshot(&self) -> AsyncTransferSnapshot {
        let counters = self.control.read_counters();
        AsyncTransferSnapshot {
            name: self.config.name.clone(),
            rank: self.config.rank,
            state: self.state(),
            device_pool_bytes: self.config.device_pool_bytes,
            host_pool_bytes: self.config.host_pool_bytes,
            extent_count: self.config.extents.len() as u32,
            submitted_cmds: counters.submitted_cmds,
            completed_cmds: counters.completed_cmds,
            canceled_cmds: counters.canceled_cmds,
            rejected_cmds: counters.rejected_cmds,
            bytes_disk_to_host: counters.bytes_disk_to_host,
            bytes_host_to_dev: counters.bytes_host_to_dev,
            bytes_disk_to_dev: counters.bytes_disk_to_dev,
            last_error: counters.last_error,
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    fn pool_fixed_buf_registration_for_test(&self, read_bytes: usize) -> Option<(bool, bool)> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let backend = inner.io_backend.as_ref()?;
        let bounce_reg = inner.bounce_pool.nbytes >= read_bytes
            && backend.is_buffer_registered(inner.bounce_pool.ptr, inner.bounce_pool.nbytes)
            && backend.is_buffer_registered(inner.bounce_pool.ptr, read_bytes);
        let host_reg = inner.host_pool.nbytes >= read_bytes
            && (backend.is_buffer_registered(inner.host_pool.ptr, inner.host_pool.nbytes)
                || backend.is_buffer_registered(inner.host_pool.ptr, read_bytes));
        Some((bounce_reg, host_reg))
    }
}

impl Drop for AsyncTransferRuntime {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[derive(Clone, Copy)]
struct WorkerCudaOps {
    context_set: unsafe extern "C" fn(Handle) -> std::ffi::c_int,
    event_create: unsafe extern "C" fn(*mut Handle, std::ffi::c_uint) -> std::ffi::c_int,
    event_record: unsafe extern "C" fn(Handle, Handle) -> std::ffi::c_int,
    event_query: unsafe extern "C" fn(Handle) -> std::ffi::c_int,
    event_destroy: unsafe extern "C" fn(Handle) -> std::ffi::c_int,
    host_device: unsafe extern "C" fn(*mut u64, Handle, std::ffi::c_uint) -> std::ffi::c_int,
    stream_wait_event: unsafe extern "C" fn(Handle, Handle, std::ffi::c_uint) -> std::ffi::c_int,
    stream_query: unsafe extern "C" fn(Handle) -> std::ffi::c_int,
    upload_async:
        unsafe extern "C" fn(u64, *const std::ffi::c_void, usize, Handle) -> std::ffi::c_int,
    download_async:
        unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize, Handle) -> std::ffi::c_int,
    stream_write_value64:
        Option<unsafe extern "C" fn(Handle, u64, u64, std::ffi::c_uint) -> std::ffi::c_int>,
    memcpy_batch: Option<MemcpyBatch>,
}

impl WorkerCudaOps {
    fn from_driver(driver: &Driver) -> Self {
        Self {
            context_set: driver.context_set,
            event_create: driver.event_create,
            event_record: driver.event_record,
            event_query: driver.event_query,
            event_destroy: driver.event_destroy,
            host_device: driver.host_device,
            stream_wait_event: driver.stream_wait_event,
            stream_query: driver.stream_query,
            upload_async: driver.upload_async,
            download_async: driver.download_async,
            stream_write_value64: driver.stream_write_value64,
            memcpy_batch: driver.memcpy_batch,
        }
    }
}

struct WorkerThreadArgs {
    config: ChannelConfig,
    cuda: WorkerCudaOps,
    driver: Option<Arc<Driver>>,
    context: usize,
    copy_stream: usize,
    d2h_stream: usize,
    host_pool_ptr: usize,
    host_pool_len: usize,
    bounce_pool_ptr: usize,
    bounce_pool_len: usize,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    drain_mode: Arc<AtomicU8>,
    atomic_state: Arc<AtomicU32>,
    fatal_error: Arc<AtomicU32>,
    io_backend: Box<dyn IoBackend>,
    ready_tx: mpsc::SyncSender<Result<()>>,
}

#[inline]
fn storage_io_priority(cmd: &ValidatedCommand) -> Option<Priority> {
    match *cmd {
        ValidatedCommand::DiskToHost { priority, .. }
        | ValidatedCommand::DiskToDev { priority, .. } => Some(priority),
        ValidatedCommand::HostToDev { .. }
        | ValidatedCommand::DevToHost { .. }
        | ValidatedCommand::CancelEpoch { .. } => None,
    }
}

/// Stagger contiguous same-priority storage reads by `worker_ordinal` before scheduler admission
/// so concurrent rank workers spread access across striped drives while keeping scheduler FIFO
/// order strictly aligned with the kernel `io_uring` SQ ring.
fn rotate_storage_runs(cmds: &mut [ValidatedCommand], worker_ordinal: usize) {
    let mut start = 0usize;
    while start < cmds.len() {
        let Some(prio) = storage_io_priority(&cmds[start]) else {
            start += 1;
            continue;
        };
        let mut end = start + 1;
        while end < cmds.len() && storage_io_priority(&cmds[end]) == Some(prio) {
            end += 1;
        }
        let len = end - start;
        if len > 1 {
            cmds[start..end].rotate_left(worker_ordinal % len);
        }
        start = end;
    }
}

fn worker_main(mut args: WorkerThreadArgs) -> WorkerExit {
    let context = args.context as Handle;
    let copy_stream = args.copy_stream as Handle;
    let d2h_stream = args.d2h_stream as Handle;
    let cuda = args.cuda;
    let check_cuda = |op: &str, status: std::ffi::c_int| -> Result<()> {
        if let Some(driver) = args.driver.as_ref() {
            driver.check(op, status)
        } else if status == 0 {
            Ok(())
        } else {
            Err(Error::execution(
                ExecutionError::Worker,
                format!("{op} failed with CUDA error {status}"),
            ))
        }
    };
    // SAFETY: The worker binds the channel's CUDA context once for its entire lifetime.
    if let Err(err) = check_cuda(
        "cuCtxSetCurrent(async_transfer_worker)",
        unsafe { (cuda.context_set)(context) },
    ) {
        let _ = args.ready_tx.send(Err(err));
        return WorkerExit::StartupFailed(args.io_backend);
    }

    let Some(host_comp_offset) = host_completions_offset(args.config.ring_capacity) else {
        let _ = args.ready_tx.send(Err(Error::execution(
            ExecutionError::Manifest,
            "async transfer host completion table offset overflow",
        )));
        return WorkerExit::StartupFailed(args.io_backend);
    };

    // Reserve enough events for every in-flight copy even if a batch falls back to singles.
    let event_pool_cap = DEFAULT_MAX_TOTAL_DMA + DEFAULT_MAX_D2H;
    let mut free_events: Vec<Handle> = Vec::with_capacity(event_pool_cap);
    for _ in 0..event_pool_cap {
        let mut ev = null_mut();
        let status = unsafe { (cuda.event_create)(&mut ev, 0x2) };
        if let Err(err) = check_cuda("cuEventCreate(async_transfer)", status) {
            for created in free_events.drain(..) {
                unsafe {
                    let _ = (cuda.event_destroy)(created);
                }
            }
            let _ = args.ready_tx.send(Err(err));
            return WorkerExit::StartupFailed(args.io_backend);
        }
        free_events.push(ev);
    }

    // Bind the I/O backend to this dedicated worker thread (enabling single-issuer deferred
    // taskrun on Linux) and register pinned pools as fixed io_uring buffers before signaling ready.
    let _ = args.io_backend.bind_worker_thread();
    let mut reg_regions: Vec<(*mut u8, usize)> = Vec::with_capacity(2);
    if args.bounce_pool_ptr != 0 && args.bounce_pool_len > 0 {
        reg_regions.push((args.bounce_pool_ptr as *mut u8, args.bounce_pool_len));
    }
    if args.host_pool_ptr != 0 && args.host_pool_len > 0 {
        reg_regions.push((args.host_pool_ptr as *mut u8, args.host_pool_len));
    }
    if !reg_regions.is_empty() {
        let _ = unsafe { args.io_backend.register_buffers(&reg_regions) };
    }

    let header = unsafe { &*(args.config.control_address as *const ControlHeader) };
    let ring_base = (args.config.control_address + HEADER_BYTES) as *const TransferCommand;
    let ring_mask = (args.config.ring_capacity as u64) - 1;
    let host_comp_base = (args.config.control_address + host_comp_offset as usize) as *const AtomicU64;
    let host_comp_gpu_base = if args.config.device_completions_base == 0 && args.use_write_value64 {
        let mut gpu_ptr = 0u64;
        if unsafe { (cuda.host_device)(&mut gpu_ptr, host_comp_base as Handle, 0) } == 0 {
            gpu_ptr
        } else {
            0
        }
    } else {
        0
    };

    let pool_alias = |ptr: usize, len: usize| {
        let mut gpu_ptr = 0u64;
        if cuda.memcpy_batch.is_some()
            && len != 0
            && unsafe { (cuda.host_device)(&mut gpu_ptr, ptr as Handle, 0) } == 0
        {
            gpu_ptr
        } else {
            0
        }
    };
    let host_pool_gpu_base = pool_alias(args.host_pool_ptr, args.host_pool_len);
    let bounce_pool_gpu_base = pool_alias(args.bounce_pool_ptr, args.bounce_pool_len);

    let mut scheduler = TransferScheduler::new(
        DEFAULT_MAX_TOTAL_IO,
        DEFAULT_MAX_BG_IO,
        DEFAULT_MAX_TOTAL_DMA,
        DEFAULT_MAX_BG_DMA,
        args.bounce_slots,
    )
    .with_max_d2h(DEFAULT_MAX_D2H);
    let _ = scheduler.start();
    header
        .worker_state
        .store(ChannelState::Running as u32, Ordering::Release);
    args.atomic_state
        .store(ChannelState::Running as u32, Ordering::Release);
    let _ = args.ready_tx.send(Ok(()));

    let mut pending_dma_events: VecDeque<PendingEventDma> =
        VecDeque::with_capacity(DEFAULT_MAX_TOTAL_DMA);
    let mut pending_d2h_events: VecDeque<PendingEventDma> =
        VecDeque::with_capacity(DEFAULT_MAX_D2H);
    let mut untracked_faulted_dmas: Vec<UntrackedFaultedDma> = Vec::new();
    let mut leaked_events: Vec<Handle> = Vec::new();
    let mut io_completions: Vec<IoCompletion> = Vec::with_capacity(DEFAULT_MAX_TOTAL_IO);
    let mut drained_cmds: Vec<ValidatedCommand> = Vec::with_capacity(64);
    let mut h2d_batch_ops = Vec::with_capacity(DEFAULT_MAX_TOTAL_DMA);
    let mut h2d_batch_dsts = [0u64; DEFAULT_MAX_TOTAL_DMA];
    let mut h2d_batch_srcs = [0u64; DEFAULT_MAX_TOTAL_DMA];
    let mut h2d_batch_sizes = [0usize; DEFAULT_MAX_TOTAL_DMA];
    let mut submit_batch = |memcpy_batch: MemcpyBatch, ops: &[BatchH2dOp]| {
        for (i, op) in ops.iter().enumerate() {
            h2d_batch_dsts[i] = op.dst_addr;
            h2d_batch_srcs[i] = op.src_gpu;
            h2d_batch_sizes[i] = op.dma.nbytes as usize;
        }
        let attrs = CopyAttributes {
            source_order: SOURCE_ORDER_STREAM,
            source_location: [0; 2],
            destination_location: [0; 2],
            flags: 0,
        };
        // SAFETY: All sources have device aliases and all destinations are disjoint.
        // The scheduler retains the ranges through event completion or confirmed drain.
        unsafe {
            memcpy_batch(
                h2d_batch_dsts.as_ptr(),
                h2d_batch_srcs.as_ptr(),
                h2d_batch_sizes.as_ptr(),
                ops.len(),
                &attrs,
                &0,
                1,
                copy_stream,
            ) == 0
        }
    };
    let worker_ordinal = NEXT_WORKER_ORDINAL.fetch_add(1, Ordering::Relaxed);

    let mut head = header.cmd_head.load(Ordering::Relaxed);
    let mut idle_spins: u32 = 0;
    let mut last_active = Instant::now();

    let update_host_comp = |slot: u32, value: u64| {
        // SAFETY: `slot < completion_slots` was validated before enqueue; `host_comp_base` stays
        // mapped until `stop()` joins this thread and teardown runs `invalidate_control()`.
        unsafe {
            update_host_completion(&*host_comp_base.add(slot as usize), value);
        }
    };

    // Enforce cross-stream causal ordering whenever a newly submitted command reuses a completion
    // slot that still has an in-flight write on the other CUDA stream (`copy_stream` vs
    // `d2h_stream`, zero overhead on distinct slots).
    let wait_other_stream_on_slot =
        |target_stream: Handle, slot: u32, other: &VecDeque<PendingEventDma>| {
            for pending in other {
                if pending.has_completion_slot(slot) {
                    let _ = unsafe { (cuda.stream_wait_event)(target_stream, pending.event, 0) };
                }
            }
        };

    // Track the highest completion value already queued per slot across all CUDA streams so
    // priority preemption (for example, a Demand transfer jumping ahead of a queued Prefetch
    // transfer reusing the same slot) cannot regress `device_completions[slot]` backwards.
    // Seed from `host_comp_base` so monotonic non-regression holds across `pause()` -> `start()`.
    let stream_comp_max: Vec<std::cell::Cell<u64>> = (0..args.config.completion_slots as usize)
        .map(|slot| {
            // SAFETY: `host_comp_base` holds `completion_slots` live 64-bit completion words.
            let prior = unsafe { (*host_comp_base.add(slot)).load(Ordering::Acquire) };
            std::cell::Cell::new(prior)
        })
        .collect();
    let should_write_stream_comp = |slot: u32, value: u64| -> bool {
        value >= stream_comp_max[slot as usize].get()
    };
    let record_stream_comp = |slot: u32, value: u64| {
        let cell = &stream_comp_max[slot as usize];
        if value > cell.get() {
            cell.set(value);
        }
    };

    let record_fatal_error = |code: ErrorCode| {
        if args
            .fatal_error
            .compare_exchange(
                ErrorCode::Ok as u32,
                code as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            header.last_error.store(code as u32, Ordering::Release);
        }
    };
    let latched_fatal_error = || -> Option<ErrorCode> {
        let raw = args.fatal_error.load(Ordering::Acquire);
        ErrorCode::from_u32(raw).filter(|code| code.is_fatal_transfer_fault())
    };
    let has_fatal_error = || latched_fatal_error().is_some();

    let signal_completion_slot = |slot: u32, value: u64, d2h_q: &VecDeque<PendingEventDma>| -> bool {
        // Serialize host-initiated completions (`DiskToHost`, `CancelEpoch`, errors) on
        // `copy_stream`, waiting on any in-flight `d2h_stream` op using `slot`.
        if args.config.device_completions_base != 0 {
            update_host_comp(slot, value);
            if !should_write_stream_comp(slot, value) {
                return true;
            }
            wait_other_stream_on_slot(copy_stream, slot, d2h_q);
            let dev_addr = args.config.device_completions_base + u64::from(slot) * 8;
            let status = if args.use_write_value64 {
                let write_fn = cuda.stream_write_value64.unwrap();
                unsafe { write_fn(copy_stream, dev_addr, value, CU_STREAM_WRITE_VALUE_DEFAULT) }
            } else {
                let host_ptr = unsafe { host_comp_base.add(slot as usize) } as *const std::ffi::c_void;
                unsafe { (cuda.upload_async)(dev_addr, host_ptr, 8, copy_stream) }
            };
            if status == 0 {
                record_stream_comp(slot, value);
                true
            } else {
                record_fatal_error(ErrorCode::CudaFailure);
                let host_sentinel = if value >= COMPLETION_ERROR_BIT {
                    value
                } else {
                    completion_error_sentinel(ErrorCode::CudaFailure)
                };
                update_host_comp(slot, host_sentinel);
                false
            }
        } else if host_comp_gpu_base != 0 {
            // When `device_completions_base == 0` with `cuStreamWriteValue64_v2`, route all
            // writes to `host_comp` through `copy_stream` so DMA writes and host-side completions
            // execute in strict FIFO order without CPU/Copy-Engine races.
            if !should_write_stream_comp(slot, value) {
                return true;
            }
            wait_other_stream_on_slot(copy_stream, slot, d2h_q);
            let write_fn = cuda.stream_write_value64.unwrap();
            let target_addr = host_comp_gpu_base + u64::from(slot) * 8;
            let status =
                unsafe { write_fn(copy_stream, target_addr, value, CU_STREAM_WRITE_VALUE_DEFAULT) };
            if status == 0 {
                record_stream_comp(slot, value);
                true
            } else {
                record_fatal_error(ErrorCode::CudaFailure);
                let host_sentinel = if value >= COMPLETION_ERROR_BIT {
                    value
                } else {
                    completion_error_sentinel(ErrorCode::CudaFailure)
                };
                update_host_comp(slot, host_sentinel);
                false
            }
        } else {
            update_host_comp(slot, value);
            true
        }
    };

    let broadcast_fatal_sentinel =
        |code: ErrorCode, d2h_q: &VecDeque<PendingEventDma>, already_broadcast: &mut bool| -> bool {
            if *already_broadcast {
                return false;
            }
            *already_broadcast = true;
            let sentinel = completion_error_sentinel(code);
            let mut cuda_ok = true;
            let mut enqueued_stream_work = false;
            for slot in 0..args.config.completion_slots {
                if cuda_ok && stream_comp_max[slot as usize].get() < COMPLETION_ERROR_BIT {
                    let wrote = signal_completion_slot(slot, sentinel, d2h_q);
                    if wrote && (args.config.device_completions_base != 0 || host_comp_gpu_base != 0)
                    {
                        enqueued_stream_work = true;
                    }
                    cuda_ok = wrote;
                } else {
                    update_host_comp(slot, sentinel);
                }
            }
            enqueued_stream_work
        };

    let publish_notice = |notice: CompletionNotice,
                          write_slot: bool,
                          d2h_q: &VecDeque<PendingEventDma>| {
        if notice.error != ErrorCode::Ok {
            if notice.error.is_fatal_transfer_fault() {
                record_fatal_error(notice.error);
            } else if !has_fatal_error() {
                header
                    .last_error
                    .store(notice.error as u32, Ordering::Release);
            }
        }
        if notice.bytes_disk_to_host != 0 {
            header
                .bytes_disk_to_host
                .fetch_add(notice.bytes_disk_to_host, Ordering::Relaxed);
        }
        if notice.bytes_host_to_dev != 0 {
            header
                .bytes_host_to_dev
                .fetch_add(notice.bytes_host_to_dev, Ordering::Relaxed);
        }
        if notice.bytes_disk_to_dev != 0 {
            header
                .bytes_disk_to_dev
                .fetch_add(notice.bytes_disk_to_dev, Ordering::Relaxed);
        }
        if write_slot {
            if let Some(slot) = notice.completion_slot {
                let value = if notice.error == ErrorCode::Ok {
                    notice.signal_value
                } else {
                    completion_error_sentinel(notice.error)
                };
                let _ = signal_completion_slot(slot, value, d2h_q);
            }
        }
    };

    // Preserve monotonic command counters across pause()/start() restarts instead of regressing
    // ControlHeader telemetry back to zero when a fresh TransferScheduler is instantiated.
    let base_submitted = header.submitted_cmds.load(Ordering::Relaxed);
    let base_completed = header.completed_cmds.load(Ordering::Relaxed);
    let base_canceled = header.canceled_cmds.load(Ordering::Relaxed);
    let base_rejected = header.rejected_cmds.load(Ordering::Relaxed);
    let sync_telemetry = |sched: &TransferScheduler| {
        header.submitted_cmds.store(
            base_submitted.saturating_add(sched.submitted_cmds),
            Ordering::Relaxed,
        );
        header.completed_cmds.store(
            base_completed.saturating_add(sched.completed_cmds),
            Ordering::Relaxed,
        );
        header.canceled_cmds.store(
            base_canceled.saturating_add(sched.canceled_cmds),
            Ordering::Relaxed,
        );
        header.rejected_cmds.store(
            base_rejected.saturating_add(sched.rejected_cmds),
            Ordering::Relaxed,
        );
        header.active_inflight.store(
            (sched.inflight_io_count()
                + sched.inflight_dma_count()
                + sched.inflight_d2h_count()
                + sched.queued_io_count()
                + sched.queued_dma_count()
                + sched.queued_d2h_count()) as u64,
            Ordering::Relaxed,
        );
    };

    while args.drain_mode.load(Ordering::Acquire) == DRAIN_NONE && !has_fatal_error() {
        let mut did_work = false;

        // 1. Observe out-of-band GPU epoch advancement before dispatching queued work.
        let gpu_epoch = header.active_epoch.load(Ordering::Acquire);
        if gpu_epoch > scheduler.active_epoch() {
            scheduler.advance_epoch(gpu_epoch);
            did_work = true;
        }

        // 2. Drain all newly published ring commands into the preemptible priority queues.
        let tail = header.cmd_tail.load(Ordering::Acquire);
        let pending = tail.wrapping_sub(head);
        if pending > u64::from(args.config.ring_capacity) {
            // Producer overran the command ring before the worker consumed older slots;
            // fail-stop the channel rather than silently dropping in-flight commands.
            for _ in 0..pending.min(u64::from(args.config.ring_capacity)) {
                scheduler.record_rejected();
            }
            record_fatal_error(ErrorCode::RingOverrun);
            head = tail;
            did_work = true;
        } else {
            drained_cmds.clear();
            while head < tail {
                let slot_idx = (head & ring_mask) as usize;
                // SAFETY: Producer wrote command before Release-storing `cmd_tail > head`.
                let cmd = unsafe { std::ptr::read_volatile(ring_base.add(slot_idx)) };
                head = head.wrapping_add(1);
                did_work = true;
                match validate_command(
                    &cmd,
                    &args.config.extents,
                    args.config.host_pool_bytes,
                    args.config.device_pool_bytes,
                    args.config.completion_slots,
                    args.config.alignment,
                    args.bounce_slot_bytes,
                ) {
                    Ok(validated) => drained_cmds.push(validated),
                    Err(code) => {
                        scheduler.record_rejected();
                        header.last_error.store(code as u32, Ordering::Release);
                    }
                }
            }
            if !drained_cmds.is_empty() {
                rotate_storage_runs(&mut drained_cmds, worker_ordinal);
                for validated in drained_cmds.drain(..) {
                    if let Some(immediate) = scheduler.enqueue(validated) {
                        publish_notice(immediate, true, &pending_d2h_events);
                    }
                }
            }
        }
        if did_work {
            header.cmd_head.store(head, Ordering::Release);
        }
        if has_fatal_error() {
            break;
        }

        // 3. Harvest completed storage reads and advance fused DiskToDev ops to DMA queue.
        io_completions.clear();
        match args.io_backend.poll_completions(&mut io_completions) {
            Ok(()) => {
                if !io_completions.is_empty() {
                    did_work = true;
                    for c in io_completions.drain(..) {
                        if let Some(notice) = scheduler.complete_io(c.op_id, c.ok) {
                            publish_notice(notice, true, &pending_d2h_events);
                        }
                    }
                }
            }
            Err(_) => {
                record_fatal_error(ErrorCode::IoFailure);
                did_work = true;
            }
        }
        if has_fatal_error() {
            break;
        }

        // 4. Harvest completed Copy Engine DMA events separately for H2D (`copy_stream`) and
        //    D2H (`d2h_stream`) so slow D2H demotions never head-of-line block H2D completions.
        loop {
            let status = {
                let Some(front) = pending_dma_events.front() else {
                    break;
                };
                unsafe { (cuda.event_query)(front.event) }
            };
            if status == CUDA_ERROR_NOT_READY {
                break;
            }
            let done = pending_dma_events.pop_front().unwrap();
            did_work = true;
            if status == 0 {
                free_events.push(done.event);
                for op in done.into_ops() {
                    if !op.failed && !has_fatal_error() {
                        let signaled_ok = match op.completion_action {
                            EventCompletionAction::None => true,
                            EventCompletionAction::HostOnly(slot, val) => {
                                update_host_comp(slot, val);
                                true
                            }
                            EventCompletionAction::HostAndDevice(slot, val) => {
                                signal_completion_slot(slot, val, &pending_d2h_events)
                            }
                        };
                        if let Some(notice) = scheduler.complete_dma(op.op_id, signaled_ok) {
                            publish_notice(notice, !signaled_ok, &pending_d2h_events);
                        }
                    } else if let Some(notice) = scheduler.complete_dma(op.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                }
            } else {
                leaked_events.push(done.event);
                for op in done.into_ops() {
                    if let Some(notice) = scheduler.mark_dma_faulted(op.op_id, op.hardware_signaled)
                    {
                        publish_notice(notice, !op.hardware_signaled, &pending_d2h_events);
                    }
                    untracked_faulted_dmas.push(UntrackedFaultedDma {
                        op_id: op.op_id,
                        kind: FaultedStreamKind::H2d,
                        pending_notice: None,
                        hardware_signaled: op.hardware_signaled,
                        host_mirror_on_drain: op
                            .completion_action
                            .host_mirror_on_drain(op.hardware_signaled),
                    });
                }
            }
        }
        loop {
            let status = {
                let Some(front) = pending_d2h_events.front() else {
                    break;
                };
                unsafe { (cuda.event_query)(front.event) }
            };
            if status == CUDA_ERROR_NOT_READY {
                break;
            }
            let done = pending_d2h_events.pop_front().unwrap();
            did_work = true;
            if status == 0 {
                free_events.push(done.event);
                for op in done.into_ops() {
                    if !op.failed && !has_fatal_error() {
                        let signaled_ok = match op.completion_action {
                            EventCompletionAction::None => true,
                            EventCompletionAction::HostOnly(slot, val) => {
                                update_host_comp(slot, val);
                                true
                            }
                            EventCompletionAction::HostAndDevice(slot, val) => {
                                signal_completion_slot(slot, val, &pending_d2h_events)
                            }
                        };
                        if let Some(notice) = scheduler.complete_d2h(op.op_id, signaled_ok) {
                            publish_notice(notice, !signaled_ok, &pending_d2h_events);
                        }
                    } else if let Some(notice) = scheduler.complete_d2h(op.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                }
            } else {
                leaked_events.push(done.event);
                for op in done.into_ops() {
                    if let Some(notice) = scheduler.mark_d2h_faulted(op.op_id, op.hardware_signaled)
                    {
                        publish_notice(notice, !op.hardware_signaled, &pending_d2h_events);
                    }
                    untracked_faulted_dmas.push(UntrackedFaultedDma {
                        op_id: op.op_id,
                        kind: FaultedStreamKind::D2h,
                        pending_notice: None,
                        hardware_signaled: op.hardware_signaled,
                        host_mirror_on_drain: op
                            .completion_action
                            .host_mirror_on_drain(op.hardware_signaled),
                    });
                }
            }
        }
        if !untracked_faulted_dmas.is_empty() {
            let mut still_pending: Vec<UntrackedFaultedDma> = Vec::new();
            for mut item in untracked_faulted_dmas.drain(..) {
                let target_stream = match item.kind {
                    FaultedStreamKind::H2d => copy_stream,
                    FaultedStreamKind::D2h => d2h_stream,
                };
                let stream_status = unsafe { (cuda.stream_query)(target_stream) };
                if stream_status == 0 {
                    did_work = true;
                    match item.kind {
                        FaultedStreamKind::H2d => {
                            let _ = scheduler.complete_dma(item.op_id, item.hardware_signaled);
                        }
                        FaultedStreamKind::D2h => {
                            let _ = scheduler.complete_d2h(item.op_id, item.hardware_signaled);
                        }
                    }
                    if item.hardware_signaled {
                        if let Some((slot, val)) = item.host_mirror_on_drain {
                            update_host_comp(slot, val);
                        }
                        if let Some(notice) = item.pending_notice.take() {
                            publish_notice(notice, false, &pending_d2h_events);
                        }
                    } else if let Some(notice) = item.pending_notice.take() {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                } else {
                    if stream_status != CUDA_ERROR_NOT_READY {
                        record_fatal_error(ErrorCode::CudaFailure);
                        if let Some(notice) = item.pending_notice.take() {
                            did_work = true;
                            publish_notice(notice, !item.hardware_signaled, &pending_d2h_events);
                        }
                    }
                    still_pending.push(item);
                }
            }
            untracked_faulted_dmas = still_pending;
        }
        if has_fatal_error() {
            break;
        }

        // 5. Submit highest-priority eligible H2D DMAs onto `copy_stream`, batching ready
        //    same-priority transfers via `cuMemcpyBatchAsync_v2` with single-copy fallback.
        let has_faulted_h2d = untracked_faulted_dmas
            .iter()
            .any(|f| f.kind == FaultedStreamKind::H2d);
        let resolve_h2d = |dma: InflightDma| {
            let (host, gpu, offset) = match dma.bounce_slot {
                Some(slot) => (
                    args.bounce_pool_ptr,
                    bounce_pool_gpu_base,
                    slot as u64 * args.bounce_slot_bytes,
                ),
                None => (
                    args.host_pool_ptr,
                    host_pool_gpu_base,
                    dma.host_offset.expect("non-bounce DMA has a host offset"),
                ),
            };
            // Command validation bounds each range by its pool. A missing device alias
            // still permits cuMemcpyHtoDAsync_v2 with the registered host pointer.
            BatchH2dOp {
                dma,
                src_host: (host + offset as usize) as *const std::ffi::c_void,
                src_gpu: if gpu == 0 { 0 } else { gpu + offset },
                dst_addr: args.config.device_pool_base + dma.device_offset,
            }
        };
        let signal_h2d_op = |dma: &InflightDma| -> PendingDmaOp {
            let mut completion_action = EventCompletionAction::None;
            let mut signal_status = 0;
            let mut hardware_signaled = false;
            if let Some(slot) = dma.completion_slot {
                if should_write_stream_comp(slot, dma.signal_value) {
                    wait_other_stream_on_slot(copy_stream, slot, &pending_d2h_events);
                    if args.use_write_value64 {
                        let writes_device_word = args.config.device_completions_base != 0;
                        let target_addr = if writes_device_word {
                            args.config.device_completions_base + u64::from(slot) * 8
                        } else {
                            host_comp_gpu_base
                                .checked_add(u64::from(slot) * 8)
                                .filter(|_| host_comp_gpu_base != 0)
                                .unwrap_or(0)
                        };
                        if target_addr != 0 {
                            let write_fn = cuda.stream_write_value64.unwrap();
                            signal_status = unsafe {
                                write_fn(
                                    copy_stream,
                                    target_addr,
                                    dma.signal_value,
                                    CU_STREAM_WRITE_VALUE_DEFAULT,
                                )
                            };
                            if signal_status == 0 {
                                record_stream_comp(slot, dma.signal_value);
                                hardware_signaled = true;
                                if writes_device_word {
                                    completion_action =
                                        EventCompletionAction::HostOnly(slot, dma.signal_value);
                                }
                            }
                        } else {
                            completion_action =
                                EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                        }
                    } else {
                        completion_action =
                            EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                    }
                }
            }
            if signal_status != 0 {
                record_fatal_error(ErrorCode::CudaFailure);
                if let Some(slot) = dma.completion_slot {
                    update_host_comp(slot, completion_error_sentinel(ErrorCode::CudaFailure));
                }
            }
            PendingDmaOp {
                op_id: dma.op_id,
                completion_slot: dma.completion_slot,
                failed: signal_status != 0,
                hardware_signaled,
                completion_action: if signal_status == 0 {
                    completion_action
                } else {
                    EventCompletionAction::None
                },
            }
        };
        while !has_faulted_h2d && !free_events.is_empty() && !has_fatal_error() {
            let Some(first_dma) = scheduler.pop_next_dma() else {
                break;
            };
            did_work = true;
            let first = resolve_h2d(first_dma);
            let mut batch_bytes = first_dma.nbytes as usize;
            let mut aliased = first.src_gpu != 0;
            h2d_batch_ops.push(first);
            if let Some(memcpy_batch) = cuda.memcpy_batch {
                while aliased && h2d_batch_ops.len() < BATCH_ENTRIES && batch_bytes < BATCH_BYTES {
                    let Some(next) = scheduler.pop_next_dma_if(|next| {
                        next.priority == first_dma.priority
                            && next.nbytes <= (BATCH_BYTES - batch_bytes) as u64
                            && h2d_batch_ops.iter().all(|op| {
                                next.device_offset >= op.dma.device_offset + op.dma.nbytes
                                    || op.dma.device_offset >= next.device_offset + next.nbytes
                            })
                    }) else {
                        break;
                    };
                    batch_bytes += next.nbytes as usize;
                    let op = resolve_h2d(next);
                    aliased = op.src_gpu != 0;
                    h2d_batch_ops.push(op);
                }
                if aliased && h2d_batch_ops.len() > 1 && submit_batch(memcpy_batch, &h2d_batch_ops) {
                    let ev = free_events.pop().unwrap();
                    let ops = h2d_batch_ops.drain(..).map(|op| {
                        if has_fatal_error() {
                            PendingDmaOp {
                                op_id: op.dma.op_id,
                                completion_slot: op.dma.completion_slot,
                                completion_action: EventCompletionAction::None,
                                failed: true,
                                hardware_signaled: false,
                            }
                        } else {
                            signal_h2d_op(&op.dma)
                        }
                    });
                    let pending = PendingEventDma::batch(ev, ops);
                    let rec_status = unsafe { (cuda.event_record)(ev, copy_stream) };
                    if rec_status == 0 {
                        pending_dma_events.push_back(pending);
                    } else {
                        free_events.push(ev);
                        record_fatal_error(ErrorCode::CudaFailure);
                        for op in pending.into_ops() {
                            let host_mirror_on_drain = op
                                .completion_action
                                .host_mirror_on_drain(op.hardware_signaled);
                            let pending_notice =
                                scheduler.mark_dma_faulted(op.op_id, op.hardware_signaled);
                            untracked_faulted_dmas.push(UntrackedFaultedDma {
                                op_id: op.op_id,
                                kind: FaultedStreamKind::H2d,
                                pending_notice,
                                hardware_signaled: op.hardware_signaled,
                                host_mirror_on_drain,
                            });
                        }
                        break;
                    }
                }
            }

            // Successful batches drained the vector. On fallback a fatal submission error
            // retires all remaining reservations without issuing further CUDA work.
            for entry in h2d_batch_ops.drain(..) {
                let dma = entry.dma;
                if has_fatal_error() {
                    let _ = scheduler.complete_dma(dma.op_id, false);
                    continue;
                }
                let ev = free_events.pop().expect("event reserved for each in-flight DMA");
                let copy_status = unsafe {
                    (cuda.upload_async)(entry.dst_addr, entry.src_host, dma.nbytes as usize, copy_stream)
                };
                if copy_status != 0 {
                    free_events.push(ev);
                    if let Some(notice) = scheduler.complete_dma(dma.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                    continue;
                }
                let op = signal_h2d_op(&dma);
                let rec_status = unsafe { (cuda.event_record)(ev, copy_stream) };
                if rec_status == 0 {
                    pending_dma_events.push_back(PendingEventDma::single(ev, op));
                } else {
                    free_events.push(ev);
                    record_fatal_error(ErrorCode::CudaFailure);
                    let host_mirror_on_drain = op
                        .completion_action
                        .host_mirror_on_drain(op.hardware_signaled);
                    let pending_notice = scheduler.mark_dma_faulted(op.op_id, op.hardware_signaled);
                    untracked_faulted_dmas.push(UntrackedFaultedDma {
                        op_id: op.op_id,
                        kind: FaultedStreamKind::H2d,
                        pending_notice,
                        hardware_signaled: op.hardware_signaled,
                        host_mirror_on_drain,
                    });
                }
            }
        }
        if has_fatal_error() {
            break;
        }

        // 5b. Submit full-duplex D2H transfers onto dedicated `d2h_stream`.
        let has_faulted_d2h = untracked_faulted_dmas
            .iter()
            .any(|f| f.kind == FaultedStreamKind::D2h);
        while !has_faulted_d2h && !free_events.is_empty() && !has_fatal_error() {
            let Some(d2h) = scheduler.pop_next_d2h() else {
                break;
            };
            did_work = true;
            let ev = free_events.pop().unwrap();
            let dst_ptr = (args.host_pool_ptr + d2h.host_offset as usize) as *mut std::ffi::c_void;
            let src_addr = args.config.device_pool_base + d2h.device_offset;
            let copy_status = unsafe {
                (cuda.download_async)(dst_ptr, src_addr, d2h.nbytes as usize, d2h_stream)
            };
            if copy_status != 0 {
                free_events.push(ev);
                if let Some(notice) = scheduler.complete_d2h(d2h.op_id, false) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
                continue;
            }

            let mut completion_action = EventCompletionAction::None;
            let mut signal_status = 0;
            let mut hardware_signaled = false;
            if let Some(slot) = d2h.completion_slot {
                if should_write_stream_comp(slot, d2h.signal_value) {
                    wait_other_stream_on_slot(d2h_stream, slot, &pending_dma_events);
                    if args.use_write_value64 {
                        let writes_device_word = args.config.device_completions_base != 0;
                        let target_addr = if writes_device_word {
                            args.config.device_completions_base + u64::from(slot) * 8
                        } else {
                            host_comp_gpu_base
                                .checked_add(u64::from(slot) * 8)
                                .filter(|_| host_comp_gpu_base != 0)
                                .unwrap_or(0)
                        };
                        if target_addr != 0 {
                            let write_fn = cuda.stream_write_value64.unwrap();
                            signal_status = unsafe {
                                write_fn(
                                    d2h_stream,
                                    target_addr,
                                    d2h.signal_value,
                                    CU_STREAM_WRITE_VALUE_DEFAULT,
                                )
                            };
                            if signal_status == 0 {
                                record_stream_comp(slot, d2h.signal_value);
                                hardware_signaled = true;
                                if writes_device_word {
                                    completion_action =
                                        EventCompletionAction::HostOnly(slot, d2h.signal_value);
                                }
                            }
                        } else {
                            completion_action =
                                EventCompletionAction::HostAndDevice(slot, d2h.signal_value);
                        }
                    } else {
                        completion_action =
                            EventCompletionAction::HostAndDevice(slot, d2h.signal_value);
                    }
                }
            }

            if signal_status != 0 {
                record_fatal_error(ErrorCode::CudaFailure);
                if let Some(slot) = d2h.completion_slot {
                    update_host_comp(slot, completion_error_sentinel(ErrorCode::CudaFailure));
                }
            }
            let rec_status = unsafe { (cuda.event_record)(ev, d2h_stream) };
            if rec_status == 0 {
                pending_d2h_events.push_back(PendingEventDma::single(
                    ev,
                    PendingDmaOp {
                        op_id: d2h.op_id,
                        completion_slot: d2h.completion_slot,
                        failed: signal_status != 0,
                        hardware_signaled,
                        completion_action: if signal_status == 0 {
                            completion_action
                        } else {
                            EventCompletionAction::None
                        },
                    },
                ));
            } else {
                free_events.push(ev);
                record_fatal_error(ErrorCode::CudaFailure);
                let host_mirror_on_drain =
                    completion_action.host_mirror_on_drain(hardware_signaled);
                let pending_notice = scheduler.mark_d2h_faulted(d2h.op_id, hardware_signaled);
                untracked_faulted_dmas.push(UntrackedFaultedDma {
                    op_id: d2h.op_id,
                    kind: FaultedStreamKind::D2h,
                    pending_notice,
                    hardware_signaled,
                    host_mirror_on_drain,
                });
                break;
            }
            if has_fatal_error() {
                break;
            }
        }
        if has_fatal_error() {
            break;
        }

        // 6. Submit highest-priority eligible storage reads (DEMAND jumps ahead of background).
        let mut submitted_io = false;
        while !has_fatal_error() {
            let Some(io_op) = scheduler.pop_next_io() else {
                break;
            };
            did_work = true;
            let dst_ptr = match (io_op.host_offset, io_op.bounce_slot) {
                (Some(off), _) => (args.host_pool_ptr + off as usize) as *mut u8,
                (None, Some(slot)) => {
                    (args.bounce_pool_ptr + slot * args.bounce_slot_bytes as usize) as *mut u8
                }
                (None, None) => {
                    if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                    continue;
                }
            };
            let res = unsafe {
                args.io_backend.submit_read(
                    io_op.op_id,
                    io_op.extent.file_index,
                    io_op.extent.offset,
                    dst_ptr,
                    io_op.extent.nbytes,
                )
            };
            if res.is_ok() {
                submitted_io = true;
                let flushed_now = scheduler
                    .unflushed_io_count()
                    .saturating_sub(args.io_backend.pending_submissions());
                if flushed_now > 0 {
                    scheduler.mark_io_flushed(flushed_now);
                }
            } else if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                publish_notice(notice, true, &pending_d2h_events);
                break;
            }
        }
        // Flush unconditionally whenever new reads were staged or earlier SQEs remain queued
        // after an EINTR/partial submit so DEMAND loads can never strand in the SQ ring.
        if submitted_io || args.io_backend.pending_submissions() > 0 {
            let flush_result = args.io_backend.flush();
            let flushed_now = scheduler
                .unflushed_io_count()
                .saturating_sub(args.io_backend.pending_submissions());
            if flushed_now > 0 {
                scheduler.mark_io_flushed(flushed_now);
                did_work = true;
            }
            if flush_result.is_err() {
                record_fatal_error(ErrorCode::IoFailure);
                break;
            }
        }
        if has_fatal_error() {
            break;
        }

        if did_work {
            sync_telemetry(&scheduler);
            idle_spins = 0;
            last_active = Instant::now();
        } else {
            idle_spins = idle_spins.saturating_add(1);
            let has_inflight = scheduler.inflight_io_count() > 0
                || scheduler.inflight_dma_count() > 0
                || scheduler.inflight_d2h_count() > 0;
            // Active-spin during serving bursts so per-layer demand doorbells avoid OS sleep
            // latency, then back off cleanly when idle between requests.
            if has_inflight || last_active.elapsed() < ACTIVE_SPIN_WINDOW {
                if idle_spins < BUSY_SPIN_LIMIT || last_active.elapsed() < ACTIVE_SPIN_WINDOW {
                    std::hint::spin_loop();
                } else if idle_spins < IDLE_SPIN_LIMIT {
                    thread::yield_now();
                } else {
                    thread::sleep(BUSY_PARK_INTERVAL);
                }
            } else if idle_spins < IDLE_SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                thread::sleep(IDLE_PARK_INTERVAL);
            }
        }
    }

    // Shutdown drain sequence: drop queued work, broadcast fatal fault sentinels when faulted,
    // cancel/drain storage I/O, and drain all Copy Engine streams.
    let _ = scheduler.begin_drain();
    header
        .worker_state
        .store(ChannelState::Draining as u32, Ordering::Release);
    args.atomic_state
        .store(ChannelState::Draining as u32, Ordering::Release);

    let mut fatal_sentinel_broadcast = false;
    // On fatal fail-stop, immediately broadcast the bit-63 fault sentinel across every completion
    // slot before storage drain so GPU waiters on queued, in-flight, or unread/overrun commands
    // unblock without stalling behind storage cancel timeouts.
    if let Some(code) = latched_fatal_error() {
        let _ = broadcast_fatal_sentinel(code, &pending_d2h_events, &mut fatal_sentinel_broadcast);
    }

    io_completions.clear();
    let io_drained = args
        .io_backend
        .cancel_and_drain(DRAIN_TIMEOUT, &mut io_completions);
    let flushed_now = scheduler
        .unflushed_io_count()
        .saturating_sub(args.io_backend.pending_submissions());
    if flushed_now > 0 {
        scheduler.mark_io_flushed(flushed_now);
    }
    let _ = args.io_backend.poll_completions(&mut io_completions);
    for c in io_completions.drain(..) {
        if let Some(notice) = scheduler.complete_io(c.op_id, c.ok) {
            // During normal stop(), publish successful in-flight DiskToHost completions while
            // ignoring AsyncCancel cancellations (c.ok == false) generated by cancel_and_drain.
            if latched_fatal_error().is_none() && notice.error == ErrorCode::Ok {
                publish_notice(notice, true, &pending_d2h_events);
            }
        }
    }

    let deadline = Instant::now() + DRAIN_TIMEOUT;
    let drain_streams = || -> bool {
        loop {
            let copy_status = unsafe { (cuda.stream_query)(copy_stream) };
            let d2h_status = unsafe { (cuda.stream_query)(d2h_stream) };
            if copy_status == 0 && d2h_status == 0 {
                return true;
            }
            let all_ok = [copy_status, d2h_status]
                .into_iter()
                .all(|s| s == 0 || s == CUDA_ERROR_NOT_READY);
            if !all_ok {
                record_fatal_error(ErrorCode::CudaFailure);
                return false;
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(1));
        }
    };
    let mut stream_drained = drain_streams();

    // Publish host-side error sentinels for any non-hardware-signaled faulted DMAs regardless of
    // whether Copy Engine stream drain succeeded.
    for item in &mut untracked_faulted_dmas {
        if !item.hardware_signaled {
            if let Some(notice) = item.pending_notice.take() {
                if let Some(slot) = notice.completion_slot {
                    update_host_comp(slot, completion_error_sentinel(notice.error));
                }
            }
        }
    }

    if stream_drained {
        let empty_d2h: VecDeque<PendingEventDma> = VecDeque::new();
        let mut enqueued_copy_stream_work = false;
        while let Some(done) = pending_dma_events.pop_front() {
            free_events.push(done.event);
            for op in done.into_ops() {
                if latched_fatal_error().is_none() {
                    if !op.failed {
                        let signaled_ok = match op.completion_action {
                            EventCompletionAction::None => true,
                            EventCompletionAction::HostOnly(slot, val) => {
                                update_host_comp(slot, val);
                                true
                            }
                            EventCompletionAction::HostAndDevice(slot, val) => {
                                let signaled = signal_completion_slot(slot, val, &empty_d2h);
                                if signaled
                                    && (args.config.device_completions_base != 0
                                        || host_comp_gpu_base != 0)
                                {
                                    enqueued_copy_stream_work = true;
                                }
                                signaled
                            }
                        };
                        if let Some(notice) = scheduler.complete_dma(op.op_id, signaled_ok) {
                            publish_notice(notice, !signaled_ok, &empty_d2h);
                        }
                    } else if let Some(notice) = scheduler.complete_dma(op.op_id, false) {
                        publish_notice(notice, true, &empty_d2h);
                    }
                } else {
                    let _ = scheduler.complete_dma(op.op_id, !op.failed);
                }
            }
        }
        while let Some(done) = pending_d2h_events.pop_front() {
            free_events.push(done.event);
            for op in done.into_ops() {
                if latched_fatal_error().is_none() {
                    if !op.failed {
                        let signaled_ok = match op.completion_action {
                            EventCompletionAction::None => true,
                            EventCompletionAction::HostOnly(slot, val) => {
                                update_host_comp(slot, val);
                                true
                            }
                            EventCompletionAction::HostAndDevice(slot, val) => {
                                let signaled = signal_completion_slot(slot, val, &empty_d2h);
                                if signaled
                                    && (args.config.device_completions_base != 0
                                        || host_comp_gpu_base != 0)
                                {
                                    enqueued_copy_stream_work = true;
                                }
                                signaled
                            }
                        };
                        if let Some(notice) = scheduler.complete_d2h(op.op_id, signaled_ok) {
                            publish_notice(notice, !signaled_ok, &empty_d2h);
                        }
                    } else if let Some(notice) = scheduler.complete_d2h(op.op_id, false) {
                        publish_notice(notice, true, &empty_d2h);
                    }
                } else {
                    let _ = scheduler.complete_d2h(op.op_id, !op.failed);
                }
            }
        }
        if let Some(code) = latched_fatal_error() {
            enqueued_copy_stream_work |=
                broadcast_fatal_sentinel(code, &empty_d2h, &mut fatal_sentinel_broadcast);
        }
        if enqueued_copy_stream_work {
            stream_drained = drain_streams();
        }
        for item in untracked_faulted_dmas.drain(..) {
            if item.hardware_signaled {
                if let Some((slot, val)) = item.host_mirror_on_drain {
                    update_host_comp(slot, val);
                }
            }
            match item.kind {
                FaultedStreamKind::H2d => {
                    let _ = scheduler.complete_dma(item.op_id, item.hardware_signaled);
                }
                FaultedStreamKind::D2h => {
                    let _ = scheduler.complete_d2h(item.op_id, item.hardware_signaled);
                }
            }
        }
        if stream_drained {
            for ev in free_events.drain(..).chain(leaked_events.drain(..)) {
                unsafe {
                    let _ = (cuda.event_destroy)(ev);
                }
            }
        }
    }
    // Ensure host completion words hold the latched fatal fault sentinel even if Copy Engine
    // drain failed or host completions were routed through `host_comp_gpu_base`.
    if let Some(code) = latched_fatal_error() {
        let sentinel = completion_error_sentinel(code);
        for slot in 0..args.config.completion_slots {
            update_host_comp(slot, sentinel);
        }
    }
    let returned_backend = if !io_drained {
        // Retain the storage backend handle until process exit so dropping `IoUring` cannot block
        // thread join on uninterruptible kernel I/O after `DRAIN_TIMEOUT` already expired.
        std::mem::forget(args.io_backend);
        None
    } else if stream_drained {
        Some(args.io_backend)
    } else {
        None
    };

    let pause = args.drain_mode.load(Ordering::Acquire) == DRAIN_PAUSE && !has_fatal_error();
    let (ok, final_state) = if pause {
        let ok = scheduler.finish_pause(io_drained && stream_drained).is_ok();
        (
            ok,
            if ok {
                ChannelState::Idle
            } else {
                ChannelState::FailedDrain
            },
        )
    } else {
        let ok = scheduler.finish_drain(io_drained && stream_drained).is_ok();
        (
            ok,
            if ok {
                ChannelState::Stopped
            } else {
                ChannelState::FailedDrain
            },
        )
    };
    header
        .worker_state
        .store(final_state as u32, Ordering::Release);
    args.atomic_state
        .store(final_state as u32, Ordering::Release);
    sync_telemetry(&scheduler);
    WorkerExit::Drained(ok, returned_backend)
}

#[cfg(all(test, unix))]
mod cuda_tests {
    use super::*;
    use crate::{
        async_transfer::ring::{
            BOUNCE_HOST_OFFSET, NO_COMPLETION_SLOT, Opcode, Priority, required_control_bytes,
        },
        runtime_core::driver::{
            CU_DEV_RESOURCE_TYPE_SM, CU_GREEN_CTX_DEFAULT_STREAM, CU_MEMHOSTREGISTER_DEVICEMAP,
            DevResource,
        },
    };
    use std::io::Write;

    static DRIVER_MEMCPY_BATCH: std::sync::LazyLock<MemcpyBatch> = std::sync::LazyLock::new(|| {
        Driver::load()
            .expect("load CUDA driver")
            .memcpy_batch
            .expect("driver exports cuMemcpyBatchAsync_v2")
    });
    static OBSERVED_BATCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    static OBSERVED_MAX_BATCH_ENTRIES: AtomicUsize = AtomicUsize::new(0);

    /// Forward to the driver's `cuMemcpyBatchAsync_v2` and record each successful call and its
    /// entry count, so a live test can confirm that the worker coalesced H2D commands.
    unsafe extern "C" fn observed_memcpy_batch(
        destinations: *const u64,
        sources: *const u64,
        sizes: *const usize,
        count: usize,
        attributes: *const CopyAttributes,
        attribute_indices: *const usize,
        attribute_count: usize,
        stream: Handle,
    ) -> std::ffi::c_int {
        // SAFETY: The worker passes the arguments it would pass to the driver entry point.
        let status = unsafe {
            (*DRIVER_MEMCPY_BATCH)(
                destinations,
                sources,
                sizes,
                count,
                attributes,
                attribute_indices,
                attribute_count,
                stream,
            )
        };
        if status == 0 {
            OBSERVED_BATCH_CALLS.fetch_add(1, Ordering::AcqRel);
            OBSERVED_MAX_BATCH_ENTRIES.fetch_max(count, Ordering::AcqRel);
        }
        status
    }

    // Some drivers can query a stream even after its context has been unbound. Observe the
    // actual binding at the call boundary so those drivers also catch a late query.
    static QUERY_CONTEXT: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn observed_green_ctx(stream: Handle, green: *mut Handle) -> i32 {
        let driver = Driver::load().unwrap();
        let mut current = null_mut();
        let status = unsafe { (driver.context_get)(&mut current) };
        if status != 0 {
            return status;
        }
        QUERY_CONTEXT.store(current as usize, Ordering::Relaxed);
        unsafe { (driver.stream_get_green_ctx.unwrap())(stream, green) }
    }

    unsafe extern "C" fn failed_green_ctx(_: Handle, _: *mut Handle) -> i32 {
        201 // CUDA_ERROR_INVALID_CONTEXT
    }

    unsafe fn check_batch_contexts(cfg: &ChannelConfig, driver: Driver, primary: Handle, device: i32) {
        let prepare = |driver: Driver, context| unsafe {
            AsyncTransferRuntime::new(
                cfg.clone(),
                Arc::new(driver),
                context,
                device,
                Box::new(crate::async_transfer::io_backend::PreadBackend::new(Vec::new())),
            )
            .unwrap()
        };
        let mut probe = driver;
        for query in [None, Some(failed_green_ctx as unsafe extern "C" fn(_, _) -> _)] {
            probe.stream_get_green_ctx = query;
            let rt = prepare(probe, primary);
            assert!(rt.cuda.memcpy_batch.is_none());
            rt.stop().unwrap();
        }

        let gc = driver.green_ctx.expect("CUDA Green Context APIs");
        let mut resource = DevResource::zeroed();
        let mut desc = null_mut();
        let mut green = null_mut();
        let mut context = null_mut();
        // SAFETY: The primary context owns the live device and mapped host allocations in
        // `cfg`. All channel streams are destroyed before releasing the Green Context.
        unsafe {
            driver.check("cuDeviceGetDevResource", (gc.device_get_dev_resource)(
                device, &mut resource, CU_DEV_RESOURCE_TYPE_SM,
            )).unwrap();
            driver.check("cuDevResourceGenerateDesc", (gc.dev_resource_generate_desc)(
                &mut desc, &mut resource, 1,
            )).unwrap();
            driver.check("cuGreenCtxCreate", (gc.green_ctx_create)(
                &mut green, desc, device, CU_GREEN_CTX_DEFAULT_STREAM,
            )).unwrap();
            driver.check("cuCtxFromGreenCtx", (gc.ctx_from_green_ctx)(&mut context, green)).unwrap();
            probe.stream_get_green_ctx = Some(observed_green_ctx);
            for previous in [null_mut(), primary] {
                driver.check("cuCtxSetCurrent", (driver.context_set)(previous)).unwrap();
                QUERY_CONTEXT.store(0, Ordering::Relaxed);
                let rt = prepare(probe, context);
                assert_eq!(QUERY_CONTEXT.load(Ordering::Relaxed), context as usize);
                assert!(rt.cuda.memcpy_batch.is_none());
                let mut restored = null_mut();
                driver.check("cuCtxGetCurrent", (driver.context_get)(&mut restored)).unwrap();
                assert_eq!(restored, previous);
                rt.stop().unwrap();
            }
            driver.check("cuGreenCtxDestroy", (gc.green_ctx_destroy)(green)).unwrap();
        }
    }

    #[test]
    fn live_cuda_async_transfer_end_to_end() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
        }
        let mut device = 0;
        let mut context = null_mut();
        unsafe {
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check("cuDevicePrimaryCtxRetain", (driver.primary_ctx_retain)(&mut context, device))
                .unwrap();
            driver.check("cuCtxSetCurrent", (driver.context_set)(context)).unwrap();
        }

        // Create a real O_DIRECT-compatible file with 4 distinct 64 KiB extents.
        let dir = std::env::temp_dir().join(format!(
            "flare-async-xfer-cuda-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes: usize = 64 * 1024;
        let mut patterns: Vec<Vec<u8>> = Vec::new();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            for ext in 0..4u8 {
                let buf: Vec<u8> = (0..extent_bytes)
                    .map(|i| ext.wrapping_mul(53).wrapping_add((i & 0xff) as u8))
                    .collect();
                f.write_all(&buf).unwrap();
                patterns.push(buf);
            }
            f.sync_all().unwrap();
        }

        let open_direct_file = || -> std::fs::File {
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

        let make_backend = |f: std::fs::File| -> Box<dyn IoBackend> {
            #[cfg(target_os = "linux")]
            {
                Box::new(
                    crate::async_transfer::io_backend::linux_uring::IoUringBackend::new(vec![f])
                        .unwrap(),
                )
            }
            #[cfg(not(target_os = "linux"))]
            {
                Box::new(crate::async_transfer::io_backend::PreadBackend::new(vec![f]))
            }
        };

        let extents: Vec<ExtentEntry> = (0..4u64)
            .map(|i| ExtentEntry {
                file_index: 0,
                offset: i * extent_bytes as u64,
                nbytes: extent_bytes as u64,
            })
            .collect();

        // Allocate device pool, device completion array, and mapped-host control region.
        let dev_pool_bytes = 2usize << 20;
        let completion_slots = 32u32;
        let ring_capacity = 64u32;
        let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
        let ctrl_alloc_bytes = ctrl_bytes.div_ceil(4096) * 4096;

        let mut dev_pool = 0u64;
        let mut dev_comp = 0u64;
        let ctrl_ptr = unsafe {
            driver
                .check("cuMemAlloc_v2(pool)", (driver.allocate)(&mut dev_pool, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemAlloc_v2(comp)",
                    (driver.allocate)(&mut dev_comp, completion_slots as usize * 8),
                )
                .unwrap();
            driver
                .check("cuMemsetD8_v2(pool)", (driver.zero)(dev_pool, 0, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemsetD8_v2(comp)",
                    (driver.zero)(dev_comp, 0, completion_slots as usize * 8),
                )
                .unwrap();
            let p = libc::mmap(
                null_mut(),
                ctrl_alloc_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            driver
                .check(
                    "cuMemHostRegister_v2(ctrl)",
                    (driver.host_register)(
                        p,
                        ctrl_alloc_bytes,
                        CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
            p
        };

        let push_cmd = |ctrl_addr: usize, cmd: TransferCommand| {
            let header = unsafe { &*(ctrl_addr as *const ControlHeader) };
            let ring_base = (ctrl_addr + HEADER_BYTES) as *mut TransferCommand;
            let tail = header.cmd_tail.load(Ordering::Relaxed);
            let idx = (tail & (ring_capacity as u64 - 1)) as usize;
            unsafe {
                std::ptr::write_volatile(ring_base.add(idx), cmd);
            }
            header.cmd_tail.store(tail + 1, Ordering::Release);
        };

        let wait_host_comp = |ctrl_addr: usize, slot: u32, expected: u64| {
            let off = host_completions_offset(ring_capacity).unwrap() as usize;
            let ptr = (ctrl_addr + off) as *const AtomicU64;
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(5) {
                if unsafe { (&*ptr.add(slot as usize)).load(Ordering::Acquire) } == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for host completion slot {slot} == {expected}");
        };

        let wait_dev_comp = |slot: u32, expected: u64| {
            let start = Instant::now();
            let mut val = 0u64;
            while start.elapsed() < Duration::from_secs(5) {
                unsafe {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2(comp)",
                            (driver.download)(
                                (&mut val as *mut u64).cast(),
                                dev_comp + u64::from(slot) * 8,
                                8,
                            ),
                        )
                        .unwrap();
                }
                if val == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for device completion slot {slot} == {expected} (got {val})");
        };

        // 1. Test 3-tier path: DISK_TO_HOST -> HOST_TO_DEV -> cuStreamWriteValue64_v2 + invalid cmd rejection.
        {
            let cfg = ChannelConfig {
                name: "cuda-3tier".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 2 << 20,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(header.abi_version, ABI_VERSION);
            assert_eq!(header.device_pool_bytes, dev_pool_bytes as u64);
            assert_eq!(header.host_pool_bytes, 2 << 20);
            assert_eq!(header.extent_count, 4);
            assert_ne!(header.flags & FLAG_DEVICE_COMPLETIONS, 0);
            assert_ne!(header.flags & FLAG_STREAM_WRITE_VALUE64, 0);

            rt.start().unwrap();
            // Startup readiness barrier guarantees worker_state == Running immediately on return.
            assert_eq!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );

            // DISK_TO_HOST extent 1 -> host_offset 0.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 1,
                    completion_slot: 0,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 1001,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 0, 1001);
            wait_dev_comp(0, 1001);

            // HOST_TO_DEV host_offset 0 -> device_offset 64 KiB, signaled via cuStreamWriteValue64_v2.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 1,
                    host_offset: 0,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 2002,
                    _reserved: 0,
                },
            );
            wait_dev_comp(1, 2002);
            wait_host_comp(ctrl_ptr as usize, 1, 2002);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext1)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[1]);

            // Fused DISK_TO_DEV with caller host_offset (extent 2 -> host 64 KiB -> dev 128 KiB).
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 2,
                    host_offset: extent_bytes as u64,
                    device_offset: 2 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 3003,
                    _reserved: 0,
                },
            );
            wait_dev_comp(2, 3003);
            wait_host_comp(ctrl_ptr as usize, 2, 3003);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext2)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 2 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);

            // Exercise Opcode::DevToHost round-trip on `d2h_stream` (dev slot 1 -> host slot 3)
            // followed by Prefetch and Demand H2D on `copy_stream` reusing slot 6 (7007 -> 7008),
            // and simultaneous Prefetch+Demand priority preemption on slot 7 (7009 + 7010)
            // verifying monotonic non-regression of `device_completions`.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DevToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 1,
                    completion_slot: 5,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 6006,
                    _reserved: 0,
                },
            );
            wait_dev_comp(5, 6006);
            wait_host_comp(ctrl_ptr as usize, 5, 6006);

            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 6,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7007,
                    _reserved: 0,
                },
            );
            wait_dev_comp(6, 7007);
            wait_host_comp(ctrl_ptr as usize, 6, 7007);
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 6,
                    host_offset: extent_bytes as u64,
                    device_offset: 5 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7008,
                    _reserved: 0,
                },
            );
            wait_dev_comp(6, 7008);
            wait_host_comp(ctrl_ptr as usize, 6, 7008);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(d2h_roundtrip)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 4 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[1]);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(h2d_dem)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 5 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);

            // Enqueue Prefetch (7009) and Demand (7010) simultaneously on slot 7 followed by a
            // trailing Prefetch barrier on slot 8 (7011). Even when Demand preempts Prefetch in
            // the priority queue, slot 7 must remain at 7010 and never regress to 7009.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 7,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7009,
                    _reserved: 0,
                },
            );
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 7,
                    host_offset: extent_bytes as u64,
                    device_offset: 5 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7010,
                    _reserved: 0,
                },
            );
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 8,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7011,
                    _reserved: 0,
                },
            );
            wait_dev_comp(7, 7010);
            wait_dev_comp(8, 7011);
            wait_host_comp(ctrl_ptr as usize, 7, 7010);
            wait_host_comp(ctrl_ptr as usize, 8, 7011);
            // Confirm slot 7 did not regress after 7009 and 7011 completed on `copy_stream`.
            wait_dev_comp(7, 7010);

            // Out-of-range extent is rejected cleanly without harming the channel.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 99,
                    completion_slot: NO_COMPLETION_SLOT,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 0,
                    _reserved: 0,
                },
            );
            // Follow with CancelEpoch so we have a deterministic barrier after the invalid command.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::CancelEpoch as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 3,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 0,
                    epoch: 5,
                    signal_value: 5005,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 3, 5005);
            wait_dev_comp(3, 5005);

            // Reuse completion slot 1 immediately across HostToDev (2002) -> DiskToHost (2010)
            // so single-stream ordering and monotonic host_comp fetch_max are exercised live.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 1,
                    host_offset: 2 * extent_bytes as u64,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 2010,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 1, 2010);
            wait_dev_comp(1, 2010);

            let snap = rt.snapshot();
            assert_eq!(snap.rejected_cmds, 1);
            assert_eq!(snap.last_error, ErrorCode::ExtentOutOfRange as u32);
            assert_eq!(snap.bytes_disk_to_host, 2 * extent_bytes as u64);
            assert_eq!(snap.bytes_host_to_dev, 6 * extent_bytes as u64);
            assert_eq!(snap.bytes_disk_to_dev, extent_bytes as u64);

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
        }

        // 1b. Exercise the fixed-buffer total-byte cap live on CUDA: bounce_pool (<= 2 MiB)
        // registers for ReadFixed while the 4 MiB cuMemHostRegister_v2-pinned THP host_pool
        // exceeds the cap and performs O_DIRECT io_uring opcode::Read fallback, followed by
        // HOST_TO_DEV and DISK_TO_DEV roundtrip verification and direct registration inspection.
        #[cfg(target_os = "linux")]
        {
            use crate::async_transfer::io_backend::linux_uring::IoUringBackend;

            unsafe {
                driver
                    .check(
                        "cuMemsetD8_v2(comp_capped)",
                        (driver.zero)(dev_comp, 0, completion_slots as usize * 8),
                    )
                    .unwrap();
            }
            let capped_backend: Box<dyn IoBackend> = Box::new(
                IoUringBackend::new_with_fixed_buf_cap(vec![open_direct_file()], Some(2 << 20))
                    .expect("create capped io_uring backend"),
            );
            let cfg = ChannelConfig {
                name: "cuda-3tier-unregistered-host-pool".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 4 << 20,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(cfg, driver.clone(), context, device, capped_backend)
                    .unwrap()
            };
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            rt.start().unwrap();
            assert_eq!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );

            // DISK_TO_HOST into unregistered cuMemHostRegister_v2-pinned host_pool via O_DIRECT Read.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 0,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 3101,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 0, 3101);
            wait_dev_comp(0, 3101);

            // HOST_TO_DEV from unregistered host_pool -> GPU.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 1,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 3102,
                    _reserved: 0,
                },
            );
            wait_dev_comp(1, 3102);
            wait_host_comp(ctrl_ptr as usize, 1, 3102);

            // DISK_TO_DEV through registered bounce pool (ReadFixed) -> GPU.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 3,
                    completion_slot: 2,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 3103,
                    _reserved: 0,
                },
            );
            wait_dev_comp(2, 3103);
            wait_host_comp(ctrl_ptr as usize, 2, 3103);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(unreg_host_pool)",
                        (driver.download)(readback.as_mut_ptr().cast(), dev_pool, extent_bytes),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(reg_bounce_pool)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[3]);

            // Pause to reclaim the exact IoUringBackend that served the transfers above and
            // directly assert that bounce_pool is ReadFixed-registered while host_pool is not.
            rt.pause().unwrap();
            assert_eq!(
                rt.pool_fixed_buf_registration_for_test(extent_bytes),
                Some((true, false)),
                "expected bounce_pool fixed-buffer registered and host_pool unregistered under 2 MiB cap"
            );

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
        }

        // 2. Batched H2D path: eight disjoint Demand `HostToDev` commands published with one
        // ring-tail store coalesce into one real `cuMemcpyBatchAsync_v2` call behind one event.
        {
            unsafe {
                driver
                    .check(
                        "cuMemsetD8_v2(comp)",
                        (driver.zero)(dev_comp, 0, completion_slots as usize * 8),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemsetD8_v2(pool)",
                        (driver.zero)(dev_pool, 0, dev_pool_bytes),
                    )
                    .unwrap();
            }
            let cfg = ChannelConfig {
                name: "cuda-batched-h2d".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 2 << 20,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let batch_available = driver.memcpy_batch.is_some() && driver.stream_get_green_ctx.is_some();
            if batch_available {
                unsafe { check_batch_contexts(&cfg, *driver, context, device) };
            }
            let mut rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            if batch_available {
                let runtime =
                    Arc::get_mut(&mut rt).expect("runtime is uniquely owned before start");
                assert!(
                    runtime.cuda.memcpy_batch.is_some(),
                    "a copy stream outside a Green Context must keep the batched H2D path"
                );
                runtime.cuda.memcpy_batch = Some(observed_memcpy_batch);

                let batch_ops = 8usize;
                let op_bytes = 64usize << 10;
                let expected: Vec<Vec<u8>> = (0..batch_ops)
                    .map(|op| {
                        (0..op_bytes)
                            .map(|i| (op as u8).wrapping_mul(29).wrapping_add((i % 251) as u8))
                            .collect()
                    })
                    .collect();
                let host_pool = rt.inner.lock().unwrap().host_pool.ptr;
                for (op, bytes) in expected.iter().enumerate() {
                    // SAFETY: The 2 MiB host pool holds all eight 64 KiB sources and the worker
                    // has not started, so no transfer reads it concurrently.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            host_pool.add(op * op_bytes),
                            op_bytes,
                        );
                    }
                }
                rt.start().unwrap();
                let calls_before = OBSERVED_BATCH_CALLS.load(Ordering::Acquire);

                // Publish every command with a single tail store so the worker drains all eight
                // in one pass before submitting H2D work.
                let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
                let ring_base = (ctrl_ptr as usize + HEADER_BYTES) as *mut TransferCommand;
                let tail = header.cmd_tail.load(Ordering::Relaxed);
                for op in 0..batch_ops {
                    let idx = ((tail + op as u64) & (ring_capacity as u64 - 1)) as usize;
                    let cmd = TransferCommand {
                        opcode: Opcode::HostToDev as u32,
                        priority: Priority::Demand as u32,
                        extent_id: 0,
                        completion_slot: 10 + op as u32,
                        host_offset: (op * op_bytes) as u64,
                        device_offset: (op * op_bytes) as u64,
                        nbytes: op_bytes as u64,
                        epoch: 1,
                        signal_value: 9000 + op as u64,
                        _reserved: 0,
                    };
                    unsafe { std::ptr::write_volatile(ring_base.add(idx), cmd) };
                }
                header
                    .cmd_tail
                    .store(tail + batch_ops as u64, Ordering::Release);

                for op in 0..batch_ops {
                    let slot = 10 + op as u32;
                    wait_dev_comp(slot, 9000 + op as u64);
                    wait_host_comp(ctrl_ptr as usize, slot, 9000 + op as u64);
                }
                let mut readback = vec![0u8; op_bytes];
                for (op, bytes) in expected.iter().enumerate() {
                    unsafe {
                        driver
                            .check(
                                "cuMemcpyDtoH_v2(batched)",
                                (driver.download)(
                                    readback.as_mut_ptr().cast(),
                                    dev_pool + (op * op_bytes) as u64,
                                    op_bytes,
                                ),
                            )
                            .unwrap();
                    }
                    assert_eq!(&readback, bytes, "device bytes of batched op {op}");
                }
                assert_eq!(
                    OBSERVED_BATCH_CALLS.load(Ordering::Acquire) - calls_before,
                    1,
                    "eight disjoint Demand H2D commands must be submitted as one batched copy"
                );
                assert_eq!(
                    OBSERVED_MAX_BATCH_ENTRIES.load(Ordering::Acquire),
                    batch_ops
                );
                let snap = rt.snapshot();
                assert_eq!(snap.completed_cmds, batch_ops as u64);
                assert_eq!(snap.bytes_host_to_dev, (batch_ops * op_bytes) as u64);
                assert_eq!(snap.last_error, ErrorCode::Ok as u32);
            } else {
                assert!(rt.cuda.memcpy_batch.is_none());
                eprintln!("skipping batched H2D sub-test: missing CUDA batch or stream query API");
            }
            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
        }

        // 3. Test RAM=0 fused DISK_TO_DEV using internal pinned bounce pool (BOUNCE_HOST_OFFSET),
        // verify explicit IoFailure completion sentinel instead of success cookie, and verify
        // `invalidate_control()` prevents UAF when `snapshot()` is called after munmap.
        let retained_rt = {
            unsafe {
                driver
                    .check("cuMemsetD8_v2(comp)", (driver.zero)(dev_comp, 0, completion_slots as usize * 8))
                    .unwrap();
            }
            let mut extents_with_eof = extents.clone();
            // Extent 4 points past end-of-file so io_uring / pread reports short read (IoFailure).
            extents_with_eof.push(ExtentEntry {
                file_index: 0,
                offset: 8 * extent_bytes as u64,
                nbytes: extent_bytes as u64,
            });
            let cfg = ChannelConfig {
                name: "cuda-ram0-bounce".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 0,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents_with_eof,
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            assert_eq!(rt.host_pool_bytes(), 0);
            rt.start().unwrap();
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );

            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 3,
                    completion_slot: 4,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 3 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 4004,
                    _reserved: 0,
                },
            );
            wait_dev_comp(4, 4004);
            wait_host_comp(ctrl_ptr as usize, 4, 4004);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext3)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 3 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[3]);

            // Trigger a real IoFailure on extent 4: both host and device completion slots must
            // observe `completion_error_sentinel(IoFailure)`, never the requested cookie `7777`.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 4,
                    completion_slot: 5,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 7777,
                    _reserved: 0,
                },
            );
            let io_err_sentinel = completion_error_sentinel(ErrorCode::IoFailure);
            wait_host_comp(ctrl_ptr as usize, 5, io_err_sentinel);
            wait_dev_comp(5, io_err_sentinel);

            // Runtime IoFailure must fail-stop the channel out of Running and latch fatal_error
            // so neither slot reuse nor further commands proceed on a faulted channel.
            let stop_wait_start = Instant::now();
            while header.worker_state.load(Ordering::Acquire) == ChannelState::Running as u32
                && stop_wait_start.elapsed() < Duration::from_secs(5)
            {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rt.fatal_error(), Some(ErrorCode::IoFailure));
            assert_ne!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );
            assert_ne!(rt.state(), ChannelState::Running);
            // Calling start() on a faulted/self-drained channel must fail rather than return Ok.
            assert!(rt.start().is_err());
            // Fail-stop drain must broadcast the fault sentinel to every completion slot so
            // waiters on sibling slots unblock cleanly.
            for slot in 0..completion_slots {
                wait_host_comp(ctrl_ptr as usize, slot, io_err_sentinel);
                wait_dev_comp(slot, io_err_sentinel);
            }

            // A follow-up valid command targeting the same slot must not execute after fail-stop.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 5,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 8888,
                    _reserved: 0,
                },
            );
            thread::sleep(Duration::from_millis(5));
            wait_host_comp(ctrl_ptr as usize, 5, io_err_sentinel);
            wait_dev_comp(5, io_err_sentinel);

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
            rt.invalidate_control();
            rt
        };

        unsafe {
            let _ = (driver.host_unregister)(ctrl_ptr);
            libc::munmap(ctrl_ptr, ctrl_alloc_bytes);
            let _ = (driver.free)(dev_comp);
            let _ = (driver.free)(dev_pool);
            let _ = (driver.context_set)(null_mut());
            let _ = (driver.primary_ctx_release)(device);
        }
        // Calling `snapshot()` after `munmap` must return captured final counters without UAF.
        let post_unmap = retained_rt.snapshot();
        assert_eq!(post_unmap.state, ChannelState::Stopped);
        assert_eq!(post_unmap.bytes_disk_to_dev, extent_bytes as u64);
        assert_eq!(post_unmap.completed_cmds, 2);
        assert_eq!(post_unmap.last_error, ErrorCode::IoFailure as u32);
        drop(retained_rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn windows_pool_oom_retains_capacity_near_the_pinning_limit() {
        let initial = (16 << 30) + (896 << 20);
        let maximum = 13 << 30;
        let mut attempts = Vec::new();
        let ((), registered) = register_host_pool(initial, true, true, |bytes| {
            attempts.push(bytes);
            if bytes > maximum {
                Err(PinFailure::mapping(
                    bytes as usize,
                    std::io::ErrorKind::OutOfMemory.into(),
                ))
            } else {
                Ok(())
            }
        })
        .unwrap();
        assert_eq!(registered, *attempts.last().unwrap());
        assert!(registered <= maximum && registered > 12 << 30);
        assert!(attempts.windows(2).all(|a| a[0] > a[1]));
        assert!(attempts.iter().all(|size| size % POOL_ALIGNMENT == 0));
    }

    #[cfg(windows)]
    #[test]
    fn host_pool_recognizes_windows_commit_exhaustion() {
        use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_COMMITMENT_LIMIT};
        for (code, retry) in [(ERROR_COMMITMENT_LIMIT, true), (ERROR_ACCESS_DENIED, false)] {
            let failure = PinFailure::mapping(4096, std::io::Error::from_raw_os_error(code as i32));
            assert_eq!(failure.out_of_memory, retry);
        }
    }

    #[test]
    fn host_pool_retries_only_automatic_memory_failures_and_can_reach_disk() {
        for (automatic, kind) in [
            (false, std::io::ErrorKind::OutOfMemory),
            (true, std::io::ErrorKind::PermissionDenied),
        ] {
            let mut attempts = 0;
            let result = register_host_pool::<()>(4 << 30, automatic, true, |bytes| {
                attempts += 1;
                Err(PinFailure::mapping(bytes as usize, kind.into()))
            });
            assert!(result.is_err());
            assert_eq!(attempts, 1);
        }
        for initial in [0, POOL_ALIGNMENT, 1 << 30, 128 << 30] {
            let mut attempts = 0;
            let (_, bytes) = register_host_pool(initial, true, true, |size| {
                attempts += 1;
                if size == 0 {
                    Ok(())
                } else {
                    Err(PinFailure::mapping(
                        size as usize,
                        std::io::ErrorKind::OutOfMemory.into(),
                    ))
                }
            })
            .unwrap();
            assert_eq!(bytes, 0);
            assert!(attempts <= 17);
        }
    }

    #[test]
    fn bounce_pool_geometry_rounds_before_capping_and_never_exceeds_reserve() {
        // Normal 4 KiB alignment with 16 MiB extent fits 32 bounce slots within 512 MiB.
        assert_eq!(
            bounce_pool_geometry_for_host(16 << 20, 4096, u64::MAX),
            (MAX_BOUNCE_SLOTS, 16 << 20)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(32 << 20, 4096, u64::MAX),
            (DEFAULT_BOUNCE_SLOTS, 32 << 20)
        );
        assert_eq!(
            max_bounce_pool_bytes_for_host(4096, u64::MAX),
            MAX_BOUNCE_POOL_BYTES
        );

        // Extent larger than MAX_BOUNCE_SLOT_BYTES disables bounce staging instead of truncating.
        assert_eq!(
            bounce_pool_geometry_for_host((32 << 20) + 4096, 4096, u64::MAX),
            (0, 0)
        );

        // Large alignment (> 32 MiB) disables bounce staging in both allocator and VRAM reserve.
        assert_eq!(
            bounce_pool_geometry_for_host(4096, 64 << 20, u64::MAX),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(64 << 20, u64::MAX), 0);
        assert_eq!(
            bounce_pool_geometry_for_host(4096, 1 << 30, u64::MAX),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(1 << 30, u64::MAX), 0);

        // Zero extent or invalid alignment disables bounce staging.
        assert_eq!(bounce_pool_geometry_for_host(0, 4096, u64::MAX), (0, 0));
        assert_eq!(bounce_pool_geometry_for_host(4096, 0, u64::MAX), (0, 0));
        assert_eq!(bounce_pool_geometry_for_host(4096, 6000, u64::MAX), (0, 0));
    }

    #[test]
    fn bounce_pool_geometry_for_host_caps_low_ram_hosts_to_64_mib() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;

        // 8 GiB host caps bounce staging to 64 MiB.
        assert_eq!(
            effective_max_bounce_pool_bytes(8 * gib),
            LOW_RAM_MAX_BOUNCE_POOL_BYTES
        );
        assert_eq!(
            max_bounce_pool_bytes_for_host(4096, 8 * gib),
            LOW_RAM_MAX_BOUNCE_POOL_BYTES
        );
        assert_eq!(bounce_pool_geometry_for_host(32 * mib, 4096, 8 * gib), (2, 32 * mib));
        assert_eq!(bounce_pool_geometry_for_host(16 * mib, 4096, 8 * gib), (4, 16 * mib));
        assert_eq!(
            bounce_pool_geometry_for_host(2 * mib, 4096, 8 * gib),
            (MAX_BOUNCE_SLOTS, 2 * mib)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(1 * mib, 4096, 8 * gib),
            (MAX_BOUNCE_SLOTS, 1 * mib)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(32 * mib + 4096, 4096, 8 * gib),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(64 << 20, 8 * gib), 0);

        // 64 GiB host, 16 GiB threshold boundary, and unknown (0) RAM use the 512 MiB cap.
        for host_ram in [64 * gib, LOW_RAM_THRESHOLD_BYTES, 0] {
            assert_eq!(
                effective_max_bounce_pool_bytes(host_ram),
                MAX_BOUNCE_POOL_BYTES
            );
            assert_eq!(
                max_bounce_pool_bytes_for_host(4096, host_ram),
                MAX_BOUNCE_POOL_BYTES
            );
            assert_eq!(
                bounce_pool_geometry_for_host(32 * mib, 4096, host_ram),
                (DEFAULT_BOUNCE_SLOTS, 32 * mib)
            );
            assert_eq!(
                bounce_pool_geometry_for_host(16 * mib, 4096, host_ram),
                (MAX_BOUNCE_SLOTS, 16 * mib)
            );
        }
    }

    #[test]
    fn update_host_completion_is_monotonic_and_preserves_error_sentinels() {
        let slot = AtomicU64::new(0);
        update_host_completion(&slot, 20);
        assert_eq!(slot.load(Ordering::Acquire), 20);
        // Deferred older DMA host mirror must not regress slot backwards on reuse.
        update_host_completion(&slot, 10);
        assert_eq!(slot.load(Ordering::Acquire), 20);
        // Error sentinel (bit 63 set) dominates all valid caller cookies and stays sticky.
        let sentinel = completion_error_sentinel(ErrorCode::CudaFailure);
        update_host_completion(&slot, sentinel);
        assert_eq!(slot.load(Ordering::Acquire), sentinel);
        update_host_completion(&slot, 999_999);
        assert_eq!(slot.load(Ordering::Acquire), sentinel);
    }

    #[cfg(unix)]
    #[test]
    fn control_region_guard_preserves_counters_and_avoids_uaf_after_munmap() {
        let len = 4096usize;
        let ptr = unsafe {
            libc::mmap(
                null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        unsafe {
            let header = &*(ptr as *const ControlHeader);
            header.submitted_cmds.store(12, Ordering::Relaxed);
            header.completed_cmds.store(11, Ordering::Relaxed);
            header.canceled_cmds.store(1, Ordering::Relaxed);
            header.rejected_cmds.store(2, Ordering::Relaxed);
            header.bytes_disk_to_host.store(4096, Ordering::Relaxed);
            header.bytes_host_to_dev.store(8192, Ordering::Relaxed);
            header.bytes_disk_to_dev.store(16384, Ordering::Relaxed);
            header
                .last_error
                .store(ErrorCode::IoFailure as u32, Ordering::Relaxed);
        }
        let guard = ControlRegionGuard::new(ptr as usize);
        assert!(guard.is_live());
        let live_counters = guard.read_counters();
        assert_eq!(live_counters.submitted_cmds, 12);
        assert_eq!(live_counters.bytes_disk_to_dev, 16384);
        assert_eq!(live_counters.last_error, ErrorCode::IoFailure as u32);

        guard.invalidate();
        assert!(!guard.is_live());
        assert_eq!(unsafe { libc::munmap(ptr, len) }, 0);

        // Post-munmap reads and worker_state stores must not touch unmapped memory.
        assert_eq!(guard.read_counters(), live_counters);
        guard.store_worker_state(ChannelState::Stopped);
        guard.invalidate();
        assert_eq!(guard.read_counters(), live_counters);
    }

    #[test]
    fn host_mirror_on_drain_preserves_hardware_signaled_host_only_completions() {
        assert_eq!(
            EventCompletionAction::HostOnly(4, 999).host_mirror_on_drain(true),
            Some((4, 999))
        );
        assert_eq!(
            EventCompletionAction::HostOnly(4, 999).host_mirror_on_drain(false),
            None
        );
        assert_eq!(
            EventCompletionAction::HostAndDevice(4, 999).host_mirror_on_drain(true),
            None
        );
        assert_eq!(EventCompletionAction::None.host_mirror_on_drain(true), None);
    }

    mod worker_main_cpu_tests {
        use super::*;
        use crate::async_transfer::ring::{
            BOUNCE_HOST_OFFSET, Opcode, required_control_bytes, validate_channel_health_paused,
        };
        use std::collections::HashSet;
        use std::ffi::{c_int, c_uint, c_void};
        use std::sync::atomic::AtomicBool;

        struct FakeCudaState {
            fail_write_value64: AtomicBool,
            fail_memcpy_batch: AtomicBool,
            fail_upload_on_call: AtomicUsize,
            fail_event_record_on_call: AtomicUsize,
            fail_write_value64_on_call: AtomicUsize,
            hold_events: AtomicBool,
            stream_queries: AtomicUsize,
            batch_calls: AtomicUsize,
            batch_entries: AtomicUsize,
            single_upload_calls: AtomicUsize,
            event_record_calls: AtomicUsize,
            write_value64_calls: AtomicUsize,
        }

        impl FakeCudaState {
            fn new() -> Box<Self> {
                Box::new(Self {
                    fail_write_value64: AtomicBool::new(false),
                    fail_memcpy_batch: AtomicBool::new(false),
                    fail_upload_on_call: AtomicUsize::new(0),
                    fail_event_record_on_call: AtomicUsize::new(0),
                    fail_write_value64_on_call: AtomicUsize::new(0),
                    hold_events: AtomicBool::new(false),
                    stream_queries: AtomicUsize::new(0),
                    batch_calls: AtomicUsize::new(0),
                    batch_entries: AtomicUsize::new(0),
                    single_upload_calls: AtomicUsize::new(0),
                    event_record_calls: AtomicUsize::new(0),
                    write_value64_calls: AtomicUsize::new(0),
                })
            }
        }

        struct FakeEvent {
            state: AtomicUsize,
        }

        unsafe extern "C" fn fake_ctx_set(_ctx: Handle) -> c_int {
            0
        }
        unsafe extern "C" fn fake_event_create(out: *mut Handle, _flags: c_uint) -> c_int {
            let ev = Box::into_raw(Box::new(FakeEvent {
                state: AtomicUsize::new(0),
            }));
            unsafe { *out = ev.cast() };
            0
        }
        unsafe extern "C" fn fake_event_record(ev: Handle, stream: Handle) -> c_int {
            if !stream.is_null() {
                let state = unsafe { &*(stream as *const FakeCudaState) };
                let call = state.event_record_calls.fetch_add(1, Ordering::AcqRel) + 1;
                let fail_on = state.fail_event_record_on_call.load(Ordering::Acquire);
                if fail_on != 0 && call == fail_on {
                    return 1;
                }
            }
            let ev = unsafe { &*(ev as *const FakeEvent) };
            ev.state.store(stream as usize, Ordering::Release);
            0
        }
        unsafe extern "C" fn fake_event_query(ev: Handle) -> c_int {
            let ev = unsafe { &*(ev as *const FakeEvent) };
            let ptr = ev.state.load(Ordering::Acquire) as *const FakeCudaState;
            if !ptr.is_null() && unsafe { &*ptr }.hold_events.load(Ordering::Acquire) {
                CUDA_ERROR_NOT_READY
            } else {
                0
            }
        }
        unsafe extern "C" fn fake_event_destroy(ev: Handle) -> c_int {
            if !ev.is_null() {
                drop(unsafe { Box::from_raw(ev as *mut FakeEvent) });
            }
            0
        }
        unsafe extern "C" fn fake_host_device(
            out: *mut u64,
            host_ptr: Handle,
            _flags: c_uint,
        ) -> c_int {
            unsafe { *out = host_ptr as u64 };
            0
        }
        unsafe extern "C" fn fake_stream_wait_event(
            _stream: Handle,
            _ev: Handle,
            _flags: c_uint,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn fake_stream_query(stream: Handle) -> c_int {
            if !stream.is_null() {
                let state = unsafe { &*(stream as *const FakeCudaState) };
                state.stream_queries.fetch_add(1, Ordering::AcqRel);
            }
            0
        }
        unsafe extern "C" fn fake_upload_async(
            dst: u64,
            src: *const c_void,
            nbytes: usize,
            stream: Handle,
        ) -> c_int {
            if !stream.is_null() {
                let state = unsafe { &*(stream as *const FakeCudaState) };
                let call = state.single_upload_calls.fetch_add(1, Ordering::AcqRel) + 1;
                let fail_on = state.fail_upload_on_call.load(Ordering::Acquire);
                if fail_on != 0 && call == fail_on {
                    return 1;
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst as *mut u8, nbytes);
            }
            0
        }
        unsafe extern "C" fn fake_memcpy_batch(
            dsts: *const u64,
            srcs: *const u64,
            sizes: *const usize,
            count: usize,
            attrs: *const CopyAttributes,
            attr_idxs: *const usize,
            num_attrs: usize,
            stream: Handle,
        ) -> c_int {
            assert_eq!(num_attrs, 1);
            assert_eq!(unsafe { *attr_idxs }, 0);
            assert_eq!(unsafe { (*attrs).source_order }, SOURCE_ORDER_STREAM);
            if !stream.is_null() {
                let state = unsafe { &*(stream as *const FakeCudaState) };
                if state.fail_memcpy_batch.load(Ordering::Acquire) {
                    return 1;
                }
            }
            for i in 0..count {
                let dst = unsafe { *dsts.add(i) } as *mut u8;
                let src = unsafe { *srcs.add(i) } as *const u8;
                let len = unsafe { *sizes.add(i) };
                unsafe {
                    std::ptr::copy_nonoverlapping(src, dst, len);
                }
            }
            if !stream.is_null() {
                let state = unsafe { &*(stream as *const FakeCudaState) };
                state.batch_entries.fetch_add(count, Ordering::Relaxed);
                state.batch_calls.fetch_add(1, Ordering::Release);
            }
            0
        }
        unsafe extern "C" fn fake_download_async(
            dst: *mut c_void,
            src: u64,
            nbytes: usize,
            _stream: Handle,
        ) -> c_int {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst.cast::<u8>(), nbytes);
            }
            0
        }
        unsafe extern "C" fn fake_write_value64(
            stream: Handle,
            addr: u64,
            value: u64,
            _flags: c_uint,
        ) -> c_int {
            let state = unsafe { &*(stream as *const FakeCudaState) };
            let call = if (value & crate::async_transfer::ring::COMPLETION_ERROR_BIT) == 0 {
                state.write_value64_calls.fetch_add(1, Ordering::AcqRel) + 1
            } else {
                0
            };
            let fail_on = state.fail_write_value64_on_call.load(Ordering::Acquire);
            if state.fail_write_value64.load(Ordering::Acquire)
                || (call != 0 && fail_on != 0 && call == fail_on)
            {
                return 1;
            }
            unsafe {
                let word = &*(addr as *const AtomicU64);
                word.store(value, Ordering::Release);
            }
            0
        }

        fn fake_cuda_ops() -> WorkerCudaOps {
            WorkerCudaOps {
                context_set: fake_ctx_set,
                event_create: fake_event_create,
                event_record: fake_event_record,
                event_query: fake_event_query,
                event_destroy: fake_event_destroy,
                host_device: fake_host_device,
                stream_wait_event: fake_stream_wait_event,
                stream_query: fake_stream_query,
                upload_async: fake_upload_async,
                download_async: fake_download_async,
                stream_write_value64: Some(fake_write_value64),
                memcpy_batch: None,
            }
        }

        struct ScriptedIoBackend {
            fail_offsets: HashSet<u64>,
            hold_offsets: HashSet<u64>,
            fail_flush: bool,
            pending: Vec<(OpId, u64)>,
            inflight_held: Vec<OpId>,
            ready: Vec<IoCompletion>,
        }

        impl ScriptedIoBackend {
            fn new() -> Self {
                Self {
                    fail_offsets: HashSet::new(),
                    hold_offsets: HashSet::new(),
                    fail_flush: false,
                    pending: Vec::new(),
                    inflight_held: Vec::new(),
                    ready: Vec::new(),
                }
            }
        }

        impl IoBackend for ScriptedIoBackend {
            unsafe fn submit_read(
                &mut self,
                op_id: OpId,
                _file_index: u32,
                offset: u64,
                _dst: *mut u8,
                _len: u64,
            ) -> std::io::Result<()> {
                self.pending.push((op_id, offset));
                Ok(())
            }

            fn pending_submissions(&self) -> usize {
                self.pending.len()
            }

            fn in_flight(&self) -> usize {
                self.pending.len() + self.inflight_held.len() + self.ready.len()
            }

            fn flush(&mut self) -> std::io::Result<()> {
                if self.fail_flush {
                    return Err(std::io::Error::other("injected flush failure"));
                }
                for (op_id, offset) in self.pending.drain(..) {
                    if self.hold_offsets.contains(&offset) {
                        self.inflight_held.push(op_id);
                    } else {
                        let ok = !self.fail_offsets.contains(&offset);
                        self.ready.push(IoCompletion { op_id, ok });
                    }
                }
                Ok(())
            }

            fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> std::io::Result<()> {
                out.append(&mut self.ready);
                Ok(())
            }

            fn cancel_and_drain(
                &mut self,
                _timeout: Duration,
                out: &mut Vec<IoCompletion>,
            ) -> bool {
                out.append(&mut self.ready);
                for (op_id, _) in self.pending.drain(..) {
                    out.push(IoCompletion { op_id, ok: false });
                }
                for op_id in self.inflight_held.drain(..) {
                    out.push(IoCompletion { op_id, ok: false });
                }
                true
            }
        }

        #[repr(C, align(64))]
        #[derive(Clone, Copy)]
        struct AlignedLine([u8; 64]);

        struct TestRig {
            control: Vec<AlignedLine>,
            dev_pool: Vec<u8>,
            host_pool: Vec<u8>,
            bounce_pool: Vec<u8>,
            dev_comp: Vec<AtomicU64>,
            cuda_state: Box<FakeCudaState>,
            ring_capacity: u32,
            completion_slots: u32,
            drain_mode: Arc<AtomicU8>,
            atomic_state: Arc<AtomicU32>,
            fatal_error: Arc<AtomicU32>,
        }

        impl TestRig {
            fn new(completion_slots: u32, bounce_slots: usize) -> Self {
                let ring_capacity = 16u32;
                let ctrl_bytes =
                    required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
                let control = vec![AlignedLine([0u8; 64]); ctrl_bytes.div_ceil(64)];
                let dev_comp = (0..completion_slots).map(|_| AtomicU64::new(0)).collect();
                Self {
                    control,
                    dev_pool: vec![0u8; 64 * 4096],
                    host_pool: vec![0u8; 64 * 4096],
                    bounce_pool: vec![0u8; bounce_slots.max(1) * 4096],
                    dev_comp,
                    cuda_state: FakeCudaState::new(),
                    ring_capacity,
                    completion_slots,
                    drain_mode: Arc::new(AtomicU8::new(DRAIN_NONE)),
                    atomic_state: Arc::new(AtomicU32::new(ChannelState::Idle as u32)),
                    fatal_error: Arc::new(AtomicU32::new(ErrorCode::Ok as u32)),
                }
            }

            fn control_addr(&self) -> usize {
                self.control.as_ptr() as usize
            }

            fn header(&self) -> &ControlHeader {
                unsafe { &*(self.control_addr() as *const ControlHeader) }
            }

            fn host_comp(&self, slot: u32) -> u64 {
                let off = host_completions_offset(self.ring_capacity).unwrap() as usize;
                let base = (self.control_addr() + off) as *const AtomicU64;
                unsafe { (*base.add(slot as usize)).load(Ordering::Acquire) }
            }

            fn dev_comp(&self, slot: u32) -> u64 {
                self.dev_comp[slot as usize].load(Ordering::Acquire)
            }

            fn push_cmd(&self, cmd: TransferCommand) {
                let header = self.header();
                let tail = header.cmd_tail.load(Ordering::Relaxed);
                let ring_base = (self.control_addr() + HEADER_BYTES) as *mut TransferCommand;
                let idx = (tail & (u64::from(self.ring_capacity) - 1)) as usize;
                unsafe { std::ptr::write_volatile(ring_base.add(idx), cmd) };
                header.cmd_tail.store(tail + 1, Ordering::Release);
            }

            fn spawn(
                &self,
                io_backend: Box<dyn IoBackend>,
                bounce_slots: usize,
                use_write_value64: bool,
            ) -> JoinHandle<WorkerExit> {
                let (ready_tx, ready_rx) = mpsc::sync_channel(1);
                let stream_ptr = (&*self.cuda_state as *const FakeCudaState) as usize;
                let extents = vec![
                    ExtentEntry { file_index: 0, offset: 0, nbytes: 4096 },
                    ExtentEntry { file_index: 0, offset: 4096, nbytes: 4096 },
                    ExtentEntry { file_index: 0, offset: 8192, nbytes: 4096 },
                ];
                let cfg = ChannelConfig {
                    name: "cpu-test".into(),
                    rank: 0,
                    device_pool_base: self.dev_pool.as_ptr() as u64,
                    device_pool_bytes: self.dev_pool.len() as u64,
                    host_pool_bytes: self.host_pool.len() as u64,
                    control_address: self.control_addr(),
                    control_bytes: required_control_bytes(
                        self.ring_capacity,
                        self.completion_slots,
                    )
                    .unwrap() as usize,
                    device_completions_base: self.dev_comp.as_ptr() as u64,
                    completion_slots: self.completion_slots,
                    ring_capacity: self.ring_capacity,
                    alignment: 4096,
                    extents,
                };
                let args = WorkerThreadArgs {
                    config: cfg,
                    cuda: fake_cuda_ops(),
                    driver: None,
                    context: 1,
                    copy_stream: stream_ptr,
                    d2h_stream: stream_ptr,
                    host_pool_ptr: self.host_pool.as_ptr() as usize,
                    host_pool_len: self.host_pool.len(),
                    bounce_pool_ptr: self.bounce_pool.as_ptr() as usize,
                    bounce_pool_len: self.bounce_pool.len(),
                    bounce_slot_bytes: 4096,
                    bounce_slots,
                    use_write_value64,
                    drain_mode: self.drain_mode.clone(),
                    atomic_state: self.atomic_state.clone(),
                    fatal_error: self.fatal_error.clone(),
                    io_backend,
                    ready_tx,
                };
                let handle = thread::spawn(move || worker_main(args));
                ready_rx.recv().unwrap().unwrap();
                handle
            }

            fn runtime(
                &self,
                io_backend: Box<dyn IoBackend>,
                bounce_slots: usize,
                use_write_value64: bool,
            ) -> Arc<AsyncTransferRuntime> {
                let stream_ptr = (&*self.cuda_state as *const FakeCudaState) as Handle;
                let extents = vec![
                    ExtentEntry { file_index: 0, offset: 0, nbytes: 4096 },
                    ExtentEntry { file_index: 0, offset: 4096, nbytes: 4096 },
                    ExtentEntry { file_index: 0, offset: 8192, nbytes: 4096 },
                ];
                let config = ChannelConfig {
                    name: "cpu-runtime-test".into(),
                    rank: 0,
                    device_pool_base: self.dev_pool.as_ptr() as u64,
                    device_pool_bytes: self.dev_pool.len() as u64,
                    host_pool_bytes: self.host_pool.len() as u64,
                    control_address: self.control_addr(),
                    control_bytes: required_control_bytes(
                        self.ring_capacity,
                        self.completion_slots,
                    )
                    .unwrap() as usize,
                    device_completions_base: self.dev_comp.as_ptr() as u64,
                    completion_slots: self.completion_slots,
                    ring_capacity: self.ring_capacity,
                    alignment: 4096,
                    extents,
                };
                let control = ControlRegionGuard::new(config.control_address);
                Arc::new(AsyncTransferRuntime {
                    config,
                    cuda: fake_cuda_ops(),
                    driver: None,
                    context: 1usize as Handle,
                    atomic_state: Arc::new(AtomicU32::new(ChannelState::Idle as u32)),
                    fatal_error: Arc::new(AtomicU32::new(ErrorCode::Ok as u32)),
                    control,
                    inner: Mutex::new(WorkerStateInner {
                        state: ChannelState::Idle,
                        drain_mode: Arc::new(AtomicU8::new(DRAIN_NONE)),
                        join_handle: None,
                        io_backend: Some(io_backend),
                        copy_stream: stream_ptr,
                        d2h_stream: stream_ptr,
                        host_pool: PinnedHostRegion {
                            ptr: self.host_pool.as_ptr() as *mut u8,
                            nbytes: self.host_pool.len(),
                            cuda_registered: false,
                        },
                        bounce_pool: PinnedHostRegion {
                            ptr: self.bounce_pool.as_ptr() as *mut u8,
                            nbytes: self.bounce_pool.len(),
                            cuda_registered: false,
                        },
                        bounce_slot_bytes: 4096,
                        bounce_slots,
                        use_write_value64,
                        released: false,
                    }),
                })
            }
        }

        #[test]
        fn worker_main_fail_stop_drain_broadcasts_sentinels_for_queued_inflight_and_dma_ops() {
            let rig = TestRig::new(8, 1);
            // Hold DMA events so an in-flight Demand HostToDev remains in pending_dma_events.
            rig.cuda_state.hold_events.store(true, Ordering::Release);
            let mut io = ScriptedIoBackend::new();
            // Extent 1 (offset 4096) stays in-flight in io_backend; extent 2 (offset 8192) fails.
            io.hold_offsets.insert(4096);
            io.fail_offsets.insert(8192);
            let handle = rig.spawn(Box::new(io), 1, false);

            // 1. In-flight Demand HostToDev on slot 1 (non-hardware-signaled because !use_write_value64).
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 101,
                _reserved: 0,
            });
            // 2. In-flight Demand DiskToDev using the sole bounce slot on slot 2 (held in io_backend).
            rig.push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 1,
                completion_slot: 2,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 4096,
                nbytes: 4096,
                epoch: 1,
                signal_value: 202,
                _reserved: 0,
            });
            // 3. Queued Demand DiskToDev on slot 3 blocked on the sole bounce slot (dropped by begin_drain).
            rig.push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 3,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 8192,
                nbytes: 4096,
                epoch: 1,
                signal_value: 303,
                _reserved: 0,
            });
            // Wait deterministically until all 3 commands are consumed and tracked (1 in-flight DMA,
            // 1 in-flight IO holding the sole bounce slot, 1 queued IO blocked on bounce), then
            // submit a failing DiskToHost on slot 4.
            let wait_start = Instant::now();
            while (rig.header().cmd_head.load(Ordering::Acquire) < 3
                || rig.header().active_inflight.load(Ordering::Acquire) < 3)
                && wait_start.elapsed() < Duration::from_secs(2)
            {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.header().cmd_head.load(Ordering::Acquire), 3);
            assert_eq!(rig.header().active_inflight.load(Ordering::Acquire), 3);
            rig.push_cmd(TransferCommand {
                opcode: Opcode::DiskToHost as u32,
                priority: Priority::Demand as u32,
                extent_id: 2,
                completion_slot: 4,
                host_offset: 4096,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 404,
                _reserved: 0,
            });

            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(
                rig.fatal_error.load(Ordering::Acquire),
                ErrorCode::IoFailure as u32
            );
            assert_eq!(
                rig.header().last_error.load(Ordering::Acquire),
                ErrorCode::IoFailure as u32
            );
            assert_eq!(
                rig.atomic_state.load(Ordering::Acquire),
                ChannelState::Stopped as u32
            );
            let sentinel = completion_error_sentinel(ErrorCode::IoFailure);
            for slot in 0..8u32 {
                assert_eq!(
                    rig.host_comp(slot),
                    sentinel,
                    "host completion slot {slot} must receive fault sentinel during fail-stop drain"
                );
                assert_eq!(
                    rig.dev_comp(slot),
                    sentinel,
                    "device completion slot {slot} must receive fault sentinel during fail-stop drain"
                );
            }
        }

        #[test]
        fn worker_main_ring_overrun_broadcasts_sentinels_across_all_slots() {
            let rig = TestRig::new(6, 2);
            let handle = rig.spawn(Box::new(ScriptedIoBackend::new()), 2, true);
            // Advance cmd_tail past ring_capacity (16) to trigger RingOverrun.
            rig.header().cmd_tail.store(32, Ordering::Release);

            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(
                rig.fatal_error.load(Ordering::Acquire),
                ErrorCode::RingOverrun as u32
            );
            assert_eq!(
                rig.header().last_error.load(Ordering::Acquire),
                ErrorCode::RingOverrun as u32
            );
            let sentinel = completion_error_sentinel(ErrorCode::RingOverrun);
            for slot in 0..6u32 {
                assert_eq!(rig.host_comp(slot), sentinel);
                assert_eq!(rig.dev_comp(slot), sentinel);
            }
        }

        #[test]
        fn worker_main_flush_failure_preserves_root_cause_last_error_under_secondary_cuda_failure()
        {
            let rig = TestRig::new(4, 2);
            // Force stream_write_value64 to fail during drain sentinel broadcast so a secondary
            // CudaFailure occurs after the primary IoFailure from io_backend.flush().
            rig.cuda_state
                .fail_write_value64
                .store(true, Ordering::Release);
            let mut io = ScriptedIoBackend::new();
            io.fail_flush = true;
            let handle = rig.spawn(Box::new(io), 2, true);

            rig.push_cmd(TransferCommand {
                opcode: Opcode::DiskToHost as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 2,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 55,
                _reserved: 0,
            });

            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(
                rig.fatal_error.load(Ordering::Acquire),
                ErrorCode::IoFailure as u32
            );
            assert_eq!(
                rig.header().last_error.load(Ordering::Acquire),
                ErrorCode::IoFailure as u32,
                "secondary CudaFailure during broadcast must not overwrite primary IoFailure"
            );
            let sentinel = completion_error_sentinel(ErrorCode::IoFailure);
            for slot in 0..4u32 {
                assert_eq!(rig.host_comp(slot), sentinel);
            }
        }

        #[test]
        fn worker_main_normal_stop_drain_publishes_host_and_device_dma_completion() {
            let rig = TestRig::new(4, 2);
            rig.cuda_state.hold_events.store(true, Ordering::Release);
            let handle = rig.spawn(Box::new(ScriptedIoBackend::new()), 2, false);

            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 2,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 777,
                _reserved: 0,
            });
            // Wait until the worker consumes the ring command and queues the DMA event.
            let wait_start = Instant::now();
            while rig.header().cmd_head.load(Ordering::Acquire) < 1
                && wait_start.elapsed() < Duration::from_secs(2)
            {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.host_comp(2), 0);
            assert_eq!(rig.dev_comp(2), 0);

            // Request clean stop while DMA is still in pending_dma_events.
            rig.drain_mode.store(DRAIN_STOP, Ordering::Release);
            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(rig.fatal_error.load(Ordering::Acquire), ErrorCode::Ok as u32);
            assert_eq!(rig.header().last_error.load(Ordering::Acquire), 0);
            assert_eq!(rig.host_comp(2), 777);
            assert_eq!(rig.dev_comp(2), 777);
            // Stream drain ran once initially and a second time after HostAndDevice upload_async.
            assert!(rig.cuda_state.stream_queries.load(Ordering::Acquire) >= 4);
        }

        #[test]
        fn async_transfer_runtime_pause_and_resume_uses_finish_pause_without_stopped_glitch() {
            let rig = TestRig::new(4, 2);
            let runtime = rig.runtime(Box::new(ScriptedIoBackend::new()), 2, true);
            assert_eq!(runtime.state(), ChannelState::Idle);
            runtime.start().unwrap();
            assert_eq!(runtime.state(), ChannelState::Running);

            // Execute one transfer so telemetry counters and slot 1 completion advance.
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 500,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.dev_comp(1) < 500 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.host_comp(1), 500);
            assert_eq!(rig.dev_comp(1), 500);

            // Observe state concurrently across pause() to prove `worker_main` calls
            // `TransferScheduler::finish_pause` and never transiently publishes `Stopped`.
            let done = Arc::new(AtomicBool::new(false));
            let saw_stopped = Arc::new(AtomicBool::new(false));
            let paused_health_failed = Arc::new(AtomicBool::new(false));
            let observer = {
                let runtime = runtime.clone();
                let done = done.clone();
                let saw_stopped = saw_stopped.clone();
                let paused_health_failed = paused_health_failed.clone();
                let ctrl_addr = rig.control_addr();
                thread::spawn(move || {
                    let header = unsafe { &*(ctrl_addr as *const ControlHeader) };
                    while !done.load(Ordering::Acquire) {
                        let st = runtime.state();
                        let hdr_st =
                            ChannelState::from_u32(header.worker_state.load(Ordering::Acquire));
                        if st == ChannelState::Stopped || hdr_st == ChannelState::Stopped {
                            saw_stopped.store(true, Ordering::Release);
                        }
                        if validate_channel_health_paused(
                            runtime.name(),
                            runtime.rank(),
                            st,
                            runtime.fatal_error(),
                        )
                        .is_err()
                        {
                            paused_health_failed.store(true, Ordering::Release);
                        }
                        thread::yield_now();
                    }
                })
            };

            runtime.pause().unwrap();
            done.store(true, Ordering::Release);
            observer.join().unwrap();

            assert!(
                !saw_stopped.load(Ordering::Acquire),
                "pause() must transition directly Draining -> Idle via finish_pause without publishing Stopped"
            );
            assert!(
                !paused_health_failed.load(Ordering::Acquire),
                "validate_channel_health_paused must stay healthy throughout pause()"
            );
            assert_eq!(runtime.state(), ChannelState::Idle);
            assert_eq!(
                ChannelState::from_u32(rig.header().worker_state.load(Ordering::Acquire)),
                ChannelState::Idle
            );
            let snap_paused = runtime.snapshot();
            assert_eq!(snap_paused.completed_cmds, 1);

            // Resume on a fresh worker thread and verify monotonic completion & telemetry.
            runtime.start().unwrap();
            assert_eq!(runtime.state(), ChannelState::Running);

            // Lower cookie (400 < 500) must not regress `dev_comp(1)` because `stream_comp_max`
            // is seeded from `host_comp_base` on restart.
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 400,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while runtime.snapshot().completed_cmds < 2 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(runtime.snapshot().completed_cmds, 2);
            assert_eq!(rig.host_comp(1), 500);
            assert_eq!(
                rig.dev_comp(1),
                500,
                "lower completion cookie after pause() -> start() must not regress device_completions"
            );

            // Higher cookie (600 > 500) advances slot 1 normally.
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 600,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.dev_comp(1) < 600 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.host_comp(1), 600);
            assert_eq!(rig.dev_comp(1), 600);
            let snap_resumed = runtime.snapshot();
            assert!(
                snap_resumed.completed_cmds >= 3,
                "ControlHeader telemetry must stay monotonic across pause -> start, got {}",
                snap_resumed.completed_cmds
            );

            runtime.stop().unwrap();
            assert_eq!(runtime.state(), ChannelState::Stopped);
        }

        #[test]
        fn async_transfer_runtime_pause_fail_stops_when_fatal_fault_latches() {
            let rig = TestRig::new(4, 2);
            let mut io = ScriptedIoBackend::new();
            io.fail_offsets.insert(8192);
            let runtime = rig.runtime(Box::new(io), 2, true);
            runtime.start().unwrap();

            rig.push_cmd(TransferCommand {
                opcode: Opcode::DiskToHost as u32,
                priority: Priority::Demand as u32,
                extent_id: 2,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 10,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while runtime.fatal_error().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(runtime.fatal_error(), Some(ErrorCode::IoFailure));

            let err = runtime.pause().unwrap_err();
            assert!(matches!(err, Error::Execution(_)), "{err:?}");
            assert_eq!(runtime.state(), ChannelState::Stopped);
            assert_eq!(
                ChannelState::from_u32(rig.header().worker_state.load(Ordering::Acquire)),
                ChannelState::Stopped
            );
            assert!(runtime.start().is_err());
            assert!(runtime.reset_control_for_wake().is_err());
        }

        #[test]
        fn async_transfer_runtime_reset_control_for_wake_clears_ring_epoch_and_completions_preserving_telemetry()
        {
            let rig = TestRig::new(4, 2);
            let runtime = rig.runtime(Box::new(ScriptedIoBackend::new()), 2, true);
            // Populate startup geometry in cache line 0 (matching `AsyncTransferRuntime::prepare`)
            // so the test proves reset_control_for_wake leaves cache line 0 intact.
            unsafe {
                let hdr = &mut *(rig.control_addr() as *mut ControlHeader);
                hdr.abi_version = ABI_VERSION;
                hdr.flags = FLAG_DEVICE_COMPLETIONS | FLAG_STREAM_WRITE_VALUE64;
                hdr.ring_capacity = 16;
                hdr.completion_slots = 4;
                hdr.device_pool_bytes = runtime.device_pool_bytes();
                hdr.host_pool_bytes = runtime.host_pool_bytes();
                hdr.device_completions_base = rig.dev_comp.as_ptr() as u64;
            }
            assert_eq!(
                runtime.device_completions_span(),
                Some((rig.dev_comp.as_ptr() as u64, 4 * 8))
            );
            runtime.start().unwrap();

            // Reset must fail while the worker is Running.
            assert!(runtime.reset_control_for_wake().is_err());

            // Advance ring tail/head, active_epoch, completion slot, and lifetime telemetry.
            rig.header().active_epoch.store(9, Ordering::Release);
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 9,
                signal_value: 500,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.dev_comp(1) < 500 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.host_comp(1), 500);
            assert_eq!(rig.dev_comp(1), 500);

            runtime.pause().unwrap();
            assert_eq!(runtime.state(), ChannelState::Idle);
            // Seed nonzero values across all cumulative cache-line-3 counters and the
            // `active_inflight` gauge to prove reset preserves every cumulative counter while
            // zeroing `active_inflight`.
            rig.header().canceled_cmds.store(3, Ordering::Release);
            rig.header().rejected_cmds.store(2, Ordering::Release);
            rig.header().bytes_disk_to_host.store(8192, Ordering::Release);
            rig.header().bytes_disk_to_dev.store(16384, Ordering::Release);
            rig.header().active_inflight.store(5, Ordering::Release);
            let snap_before = runtime.snapshot();
            assert_eq!(snap_before.completed_cmds, 1);
            assert_eq!(snap_before.canceled_cmds, 3);
            assert_eq!(snap_before.rejected_cmds, 2);
            assert_eq!(snap_before.bytes_disk_to_host, 8192);
            assert_eq!(snap_before.bytes_host_to_dev, 4096);
            assert_eq!(snap_before.bytes_disk_to_dev, 16384);
            assert_eq!(rig.header().active_inflight.load(Ordering::Acquire), 5);
            assert!(rig.header().cmd_tail.load(Ordering::Acquire) > 0);
            assert!(rig.header().cmd_head.load(Ordering::Acquire) > 0);
            assert_eq!(rig.header().active_epoch.load(Ordering::Acquire), 9);

            // Reset control state while paused in Idle and zero mock device_completions to match
            // VMM wake behavior.
            runtime.reset_control_for_wake().unwrap();
            for slot in &rig.dev_comp {
                slot.store(0, Ordering::Release);
            }

            // Geometry and cumulative lifetime telemetry counters must survive reset unchanged.
            let hdr = rig.header();
            assert_eq!(hdr.abi_version, ABI_VERSION);
            assert_eq!(hdr.ring_capacity, 16);
            assert_eq!(hdr.completion_slots, 4);
            assert_eq!(hdr.device_pool_bytes, runtime.device_pool_bytes());
            assert_eq!(hdr.host_pool_bytes, runtime.host_pool_bytes());
            assert_eq!(hdr.cmd_tail.load(Ordering::Acquire), 0);
            assert_eq!(hdr.cmd_head.load(Ordering::Acquire), 0);
            assert_eq!(hdr.active_epoch.load(Ordering::Acquire), 0);
            assert_eq!(hdr.active_inflight.load(Ordering::Acquire), 0);
            for slot in 0..4u32 {
                assert_eq!(rig.host_comp(slot), 0);
            }
            let snap_after_reset = runtime.snapshot();
            assert_eq!(snap_after_reset.submitted_cmds, snap_before.submitted_cmds);
            assert_eq!(snap_after_reset.completed_cmds, snap_before.completed_cmds);
            assert_eq!(snap_after_reset.canceled_cmds, snap_before.canceled_cmds);
            assert_eq!(snap_after_reset.rejected_cmds, snap_before.rejected_cmds);
            assert_eq!(
                snap_after_reset.bytes_disk_to_host,
                snap_before.bytes_disk_to_host
            );
            assert_eq!(
                snap_after_reset.bytes_host_to_dev,
                snap_before.bytes_host_to_dev
            );
            assert_eq!(
                snap_after_reset.bytes_disk_to_dev,
                snap_before.bytes_disk_to_dev
            );

            // Restart worker and verify both lower cookies (100 < 500) and lower background epochs
            // (epoch 1 < prior epoch 9) execute cleanly without suppression or spurious cancellation.
            runtime.start().unwrap();
            rig.push_cmd(TransferCommand {
                opcode: Opcode::HostToDev as u32,
                priority: Priority::Prefetch as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: 0,
                device_offset: 0,
                nbytes: 4096,
                epoch: 1,
                signal_value: 100,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.dev_comp(1) < 100 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(rig.host_comp(1), 100);
            assert_eq!(rig.dev_comp(1), 100);
            let snap_after_wake = runtime.snapshot();
            assert_eq!(snap_after_wake.completed_cmds, 2);
            assert_eq!(snap_after_wake.canceled_cmds, snap_before.canceled_cmds);
            assert_eq!(snap_after_wake.bytes_host_to_dev, 8192);

            // Invalidated control region and Stopped state must reject reset_control_for_wake.
            runtime.pause().unwrap();
            runtime.invalidate_control();
            assert!(runtime.reset_control_for_wake().is_err());
            runtime.stop().unwrap();
            assert!(runtime.reset_control_for_wake().is_err());
        }

        #[test]
        fn batched_h2d_uses_memcpy_batch_single_event_and_falls_back_on_error() {
            for fail_batch in [false, true] {
                let mut rig = TestRig::new(64, 16);
                for i in 0..8usize {
                    let base = i * 4096;
                    rig.host_pool[base..base + 4096].fill((0x20 + i) as u8);
                }
                rig.cuda_state
                    .fail_memcpy_batch
                    .store(fail_batch, Ordering::Release);
                // Stage 6 same-priority Demand H2D commands BEFORE spawning the worker so the
                // worker drains all 6 together and coalesces them into a single batch.
                for i in 0..6u64 {
                    rig.push_cmd(TransferCommand {
                        opcode: Opcode::HostToDev as u32,
                        priority: Priority::Demand as u32,
                        extent_id: 0,
                        completion_slot: i as u32,
                        host_offset: i * 4096,
                        device_offset: i * 4096,
                        nbytes: 4096,
                        epoch: 0,
                        signal_value: 100 + i,
                        _reserved: 0,
                    });
                }
                let mut ops = fake_cuda_ops();
                ops.memcpy_batch = Some(fake_memcpy_batch);
                let stream_ptr = (&*rig.cuda_state as *const FakeCudaState) as usize;
                let (ready_tx, ready_rx) = mpsc::sync_channel(1);
                let cfg = ChannelConfig {
                    name: "batch-test".into(),
                    rank: 0,
                    device_pool_base: rig.dev_pool.as_ptr() as u64,
                    device_pool_bytes: rig.dev_pool.len() as u64,
                    host_pool_bytes: rig.host_pool.len() as u64,
                    control_address: rig.control_addr(),
                    control_bytes: required_control_bytes(rig.ring_capacity, rig.completion_slots)
                        .unwrap() as usize,
                    device_completions_base: rig.dev_comp.as_ptr() as u64,
                    completion_slots: rig.completion_slots,
                    ring_capacity: rig.ring_capacity,
                    alignment: 4096,
                    extents: vec![ExtentEntry {
                        file_index: 0,
                        offset: 0,
                        nbytes: 4096,
                    }],
                };
                let args = WorkerThreadArgs {
                    config: cfg,
                    cuda: ops,
                    driver: None,
                    context: 1,
                    copy_stream: stream_ptr,
                    d2h_stream: stream_ptr,
                    host_pool_ptr: rig.host_pool.as_ptr() as usize,
                    host_pool_len: rig.host_pool.len(),
                    bounce_pool_ptr: rig.bounce_pool.as_ptr() as usize,
                    bounce_pool_len: rig.bounce_pool.len(),
                    bounce_slot_bytes: 4096,
                    bounce_slots: 4,
                    use_write_value64: true,
                    drain_mode: rig.drain_mode.clone(),
                    atomic_state: rig.atomic_state.clone(),
                    fatal_error: rig.fatal_error.clone(),
                    io_backend: Box::new(ScriptedIoBackend::new()),
                    ready_tx,
                };
                let handle = thread::spawn(move || worker_main(args));
                ready_rx.recv().unwrap().unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                while (0..6u32).any(|s| rig.dev_comp(s) < 100 + u64::from(s))
                    && Instant::now() < deadline
                {
                    thread::sleep(Duration::from_micros(50));
                }
                rig.drain_mode.store(DRAIN_STOP, Ordering::Release);
                let exit = handle.join().unwrap();
                assert!(matches!(exit, WorkerExit::Drained(true, _)));
                for i in 0..6usize {
                    assert_eq!(rig.dev_comp(i as u32), 100 + i as u64);
                    assert_eq!(rig.host_comp(i as u32), 100 + i as u64);
                    let base = i * 4096;
                    assert!(
                        rig.dev_pool[base..base + 4096]
                            .iter()
                            .all(|&b| b == (0x20 + i) as u8),
                        "H2D data mismatch on op {i} (fail_batch={fail_batch})"
                    );
                }
                if !fail_batch {
                    assert_eq!(rig.cuda_state.batch_calls.load(Ordering::Acquire), 1);
                    assert_eq!(rig.cuda_state.batch_entries.load(Ordering::Acquire), 6);
                    assert_eq!(
                        rig.cuda_state.single_upload_calls.load(Ordering::Acquire),
                        0
                    );
                    assert_eq!(
                        rig.cuda_state.event_record_calls.load(Ordering::Acquire),
                        1,
                        "batched H2D must record a single CUDA event for all 6 ops"
                    );
                } else {
                    assert_eq!(rig.cuda_state.batch_calls.load(Ordering::Acquire), 0);
                    assert_eq!(
                        rig.cuda_state.single_upload_calls.load(Ordering::Acquire),
                        6
                    );
                    assert_eq!(rig.cuda_state.event_record_calls.load(Ordering::Acquire), 6);
                }
            }
        }

        #[test]
        fn batched_h2d_drains_cleanly_while_batch_event_is_held() {
            let mut rig = TestRig::new(64, 16);
            rig.cuda_state.hold_events.store(true, Ordering::Release);
            for i in 0..4u64 {
                let base = (i as usize) * 4096;
                rig.host_pool[base..base + 4096].fill((0x40 + i) as u8);
                rig.push_cmd(TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 0,
                    completion_slot: i as u32,
                    host_offset: i * 4096,
                    device_offset: i * 4096,
                    nbytes: 4096,
                    epoch: 0,
                    signal_value: 200 + i,
                    _reserved: 0,
                });
            }
            let mut ops = fake_cuda_ops();
            ops.memcpy_batch = Some(fake_memcpy_batch);
            let stream_ptr = (&*rig.cuda_state as *const FakeCudaState) as usize;
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let cfg = ChannelConfig {
                name: "batch-drain".into(),
                rank: 0,
                device_pool_base: rig.dev_pool.as_ptr() as u64,
                device_pool_bytes: rig.dev_pool.len() as u64,
                host_pool_bytes: rig.host_pool.len() as u64,
                control_address: rig.control_addr(),
                control_bytes: required_control_bytes(rig.ring_capacity, rig.completion_slots)
                    .unwrap() as usize,
                device_completions_base: rig.dev_comp.as_ptr() as u64,
                completion_slots: rig.completion_slots,
                ring_capacity: rig.ring_capacity,
                alignment: 4096,
                extents: vec![ExtentEntry {
                    file_index: 0,
                    offset: 0,
                    nbytes: 4096,
                }],
            };
            let args = WorkerThreadArgs {
                config: cfg,
                cuda: ops,
                driver: None,
                context: 1,
                copy_stream: stream_ptr,
                d2h_stream: stream_ptr,
                host_pool_ptr: rig.host_pool.as_ptr() as usize,
                host_pool_len: rig.host_pool.len(),
                bounce_pool_ptr: rig.bounce_pool.as_ptr() as usize,
                bounce_pool_len: rig.bounce_pool.len(),
                bounce_slot_bytes: 4096,
                bounce_slots: 4,
                use_write_value64: true,
                drain_mode: rig.drain_mode.clone(),
                atomic_state: rig.atomic_state.clone(),
                fatal_error: rig.fatal_error.clone(),
                io_backend: Box::new(ScriptedIoBackend::new()),
                ready_tx,
            };
            let handle = thread::spawn(move || worker_main(args));
            ready_rx.recv().unwrap().unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.cuda_state.batch_calls.load(Ordering::Acquire) == 0
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_micros(50));
            }
            // Stop and join worker before asserting so TestRig buffers are never dropped while worker runs.
            rig.drain_mode.store(DRAIN_STOP, Ordering::Release);
            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(rig.cuda_state.batch_calls.load(Ordering::Acquire), 1);
            assert_eq!(rig.cuda_state.batch_entries.load(Ordering::Acquire), 4);
            for i in 0..4u32 {
                assert_eq!(rig.dev_comp(i), 200 + u64::from(i));
                assert_eq!(rig.host_comp(i), 200 + u64::from(i));
            }
        }

        #[test]
        fn batched_h2d_splits_overlapping_device_destinations() {
            let mut rig = TestRig::new(64, 16);
            rig.host_pool[0..4096].fill(0x11);
            rig.host_pool[4096..8192].fill(0x22);
            rig.host_pool[8192..12288].fill(0x33);
            // Op 0 writes dev[0..4096], op 1 overlaps dev[0..4096], op 2 writes disjoint dev[4096..8192].
            // Overlapping destinations must never be coalesced into one cuMemcpyBatchAsync_v2 call.
            for (i, (hoff, doff, sig)) in [(0u64, 0u64, 10u64), (4096, 0, 11), (8192, 4096, 12)]
                .into_iter()
                .enumerate()
            {
                rig.push_cmd(TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: i as u32,
                    host_offset: hoff,
                    device_offset: doff,
                    nbytes: 4096,
                    epoch: 0,
                    signal_value: sig,
                    _reserved: 0,
                });
            }
            let mut ops = fake_cuda_ops();
            ops.memcpy_batch = Some(fake_memcpy_batch);
            let stream_ptr = (&*rig.cuda_state as *const FakeCudaState) as usize;
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let cfg = ChannelConfig {
                name: "batch-overlap".into(),
                rank: 0,
                device_pool_base: rig.dev_pool.as_ptr() as u64,
                device_pool_bytes: rig.dev_pool.len() as u64,
                host_pool_bytes: rig.host_pool.len() as u64,
                control_address: rig.control_addr(),
                control_bytes: required_control_bytes(rig.ring_capacity, rig.completion_slots)
                    .unwrap() as usize,
                device_completions_base: rig.dev_comp.as_ptr() as u64,
                completion_slots: rig.completion_slots,
                ring_capacity: rig.ring_capacity,
                alignment: 4096,
                extents: vec![ExtentEntry {
                    file_index: 0,
                    offset: 0,
                    nbytes: 4096,
                }],
            };
            let args = WorkerThreadArgs {
                config: cfg,
                cuda: ops,
                driver: None,
                context: 1,
                copy_stream: stream_ptr,
                d2h_stream: stream_ptr,
                host_pool_ptr: rig.host_pool.as_ptr() as usize,
                host_pool_len: rig.host_pool.len(),
                bounce_pool_ptr: rig.bounce_pool.as_ptr() as usize,
                bounce_pool_len: rig.bounce_pool.len(),
                bounce_slot_bytes: 4096,
                bounce_slots: 4,
                use_write_value64: true,
                drain_mode: rig.drain_mode.clone(),
                atomic_state: rig.atomic_state.clone(),
                fatal_error: rig.fatal_error.clone(),
                io_backend: Box::new(ScriptedIoBackend::new()),
                ready_tx,
            };
            let handle = thread::spawn(move || worker_main(args));
            ready_rx.recv().unwrap().unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while rig.dev_comp(2) < 12 && Instant::now() < deadline {
                thread::sleep(Duration::from_micros(50));
            }
            rig.drain_mode.store(DRAIN_STOP, Ordering::Release);
            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            // Op 0 runs alone (single upload), then ops 1 + 2 (disjoint) batch together.
            assert_eq!(
                rig.cuda_state.single_upload_calls.load(Ordering::Acquire),
                1
            );
            assert_eq!(rig.cuda_state.batch_calls.load(Ordering::Acquire), 1);
            assert_eq!(rig.cuda_state.batch_entries.load(Ordering::Acquire), 2);
            // FIFO overwrite order preserved: dev[0..4096] holds op 1 (0x22), dev[4096..8192] holds op 2 (0x33).
            assert!(rig.dev_pool[0..4096].iter().all(|&b| b == 0x22));
            assert!(rig.dev_pool[4096..8192].iter().all(|&b| b == 0x33));
        }

        #[test]
        fn batched_h2d_fallback_retires_remaining_ops_on_fatal_error() {
            for fail_event_record in [false, true] {
                let rig = TestRig::new(64, 16);
                rig.cuda_state
                    .fail_memcpy_batch
                    .store(true, Ordering::Release);
                if fail_event_record {
                    rig.cuda_state
                        .fail_event_record_on_call
                        .store(1, Ordering::Release);
                } else {
                    rig.cuda_state
                        .fail_upload_on_call
                        .store(1, Ordering::Release);
                }
                for i in 0..4u64 {
                    rig.push_cmd(TransferCommand {
                        opcode: Opcode::HostToDev as u32,
                        priority: Priority::Demand as u32,
                        extent_id: 0,
                        completion_slot: i as u32,
                        host_offset: i * 4096,
                        device_offset: i * 4096,
                        nbytes: 4096,
                        epoch: 0,
                        signal_value: 300 + i,
                        _reserved: 0,
                    });
                }
                let mut ops = fake_cuda_ops();
                ops.memcpy_batch = Some(fake_memcpy_batch);
                let stream_ptr = (&*rig.cuda_state as *const FakeCudaState) as usize;
                let (ready_tx, ready_rx) = mpsc::sync_channel(1);
                let cfg = ChannelConfig {
                    name: "batch-fallback-fatal".into(),
                    rank: 0,
                    device_pool_base: rig.dev_pool.as_ptr() as u64,
                    device_pool_bytes: rig.dev_pool.len() as u64,
                    host_pool_bytes: rig.host_pool.len() as u64,
                    control_address: rig.control_addr(),
                    control_bytes: required_control_bytes(rig.ring_capacity, rig.completion_slots)
                        .unwrap() as usize,
                    device_completions_base: rig.dev_comp.as_ptr() as u64,
                    completion_slots: rig.completion_slots,
                    ring_capacity: rig.ring_capacity,
                    alignment: 4096,
                    extents: vec![ExtentEntry {
                        file_index: 0,
                        offset: 0,
                        nbytes: 4096,
                    }],
                };
                let args = WorkerThreadArgs {
                    config: cfg,
                    cuda: ops,
                    driver: None,
                    context: 1,
                    copy_stream: stream_ptr,
                    d2h_stream: stream_ptr,
                    host_pool_ptr: rig.host_pool.as_ptr() as usize,
                    host_pool_len: rig.host_pool.len(),
                    bounce_pool_ptr: rig.bounce_pool.as_ptr() as usize,
                    bounce_pool_len: rig.bounce_pool.len(),
                    bounce_slot_bytes: 4096,
                    bounce_slots: 4,
                    use_write_value64: true,
                    drain_mode: rig.drain_mode.clone(),
                    atomic_state: rig.atomic_state.clone(),
                    fatal_error: rig.fatal_error.clone(),
                    io_backend: Box::new(ScriptedIoBackend::new()),
                    ready_tx,
                };
                let handle = thread::spawn(move || worker_main(args));
                ready_rx.recv().unwrap().unwrap();
                let exit = handle.join().unwrap();
                // Remaining pre-popped ops must be retired cleanly (no stranded inflight_dma ->
                // clean drain `Drained(true, _)` rather than `FailedDrain`).
                assert!(
                    matches!(exit, WorkerExit::Drained(true, _)),
                    "fail_event_record={fail_event_record}: expected clean drain without orphaned inflight ops"
                );
                assert_eq!(
                    rig.cuda_state.single_upload_calls.load(Ordering::Acquire),
                    1,
                    "fail_event_record={fail_event_record}: must stop fallback submissions after fatal error"
                );
                assert_ne!(rig.fatal_error.load(Ordering::Acquire), 0);
            }
        }

        #[test]
        fn batched_h2d_stops_signaling_after_fatal_stream_write() {
            let rig = TestRig::new(64, 16);
            rig.cuda_state
                .fail_write_value64_on_call
                .store(1, Ordering::Release);
            for i in 0..3u64 {
                rig.push_cmd(TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: i as u32,
                    host_offset: i * 4096,
                    device_offset: i * 4096,
                    nbytes: 4096,
                    epoch: 0,
                    signal_value: 400 + i,
                    _reserved: 0,
                });
            }
            let mut ops = fake_cuda_ops();
            ops.memcpy_batch = Some(fake_memcpy_batch);
            let stream_ptr = (&*rig.cuda_state as *const FakeCudaState) as usize;
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let cfg = ChannelConfig {
                name: "batch-fatal-signal".into(),
                rank: 0,
                device_pool_base: rig.dev_pool.as_ptr() as u64,
                device_pool_bytes: rig.dev_pool.len() as u64,
                host_pool_bytes: rig.host_pool.len() as u64,
                control_address: rig.control_addr(),
                control_bytes: required_control_bytes(rig.ring_capacity, rig.completion_slots)
                    .unwrap() as usize,
                device_completions_base: rig.dev_comp.as_ptr() as u64,
                completion_slots: rig.completion_slots,
                ring_capacity: rig.ring_capacity,
                alignment: 4096,
                extents: vec![ExtentEntry {
                    file_index: 0,
                    offset: 0,
                    nbytes: 4096,
                }],
            };
            let args = WorkerThreadArgs {
                config: cfg,
                cuda: ops,
                driver: None,
                context: 1,
                copy_stream: stream_ptr,
                d2h_stream: stream_ptr,
                host_pool_ptr: rig.host_pool.as_ptr() as usize,
                host_pool_len: rig.host_pool.len(),
                bounce_pool_ptr: rig.bounce_pool.as_ptr() as usize,
                bounce_pool_len: rig.bounce_pool.len(),
                bounce_slot_bytes: 4096,
                bounce_slots: 4,
                use_write_value64: true,
                drain_mode: rig.drain_mode.clone(),
                atomic_state: rig.atomic_state.clone(),
                fatal_error: rig.fatal_error.clone(),
                io_backend: Box::new(ScriptedIoBackend::new()),
                ready_tx,
            };
            let handle = thread::spawn(move || worker_main(args));
            ready_rx.recv().unwrap().unwrap();
            let exit = handle.join().unwrap();
            assert!(matches!(exit, WorkerExit::Drained(true, _)));
            assert_eq!(rig.cuda_state.batch_calls.load(Ordering::Acquire), 1);
            // Op 0's stream_write_value64 failed and latched fatal error; ops 1 and 2 must NOT
            // call stream_write_value64 or publish success cookies.
            assert_eq!(
                rig.cuda_state.write_value64_calls.load(Ordering::Acquire),
                1
            );
            assert_ne!(
                rig.dev_comp(0) & crate::async_transfer::ring::COMPLETION_ERROR_BIT,
                0
            );
            assert_ne!(
                rig.dev_comp(1) & crate::async_transfer::ring::COMPLETION_ERROR_BIT,
                0
            );
            assert_ne!(
                rig.dev_comp(2) & crate::async_transfer::ring::COMPLETION_ERROR_BIT,
                0
            );
        }
    }
}
