/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Choose physical cache capacities within reserved virtual address ranges.

use std::collections::HashMap;
use std::num::NonZeroU64;

use crate::model::contract::CodecLayout;
use flare_selene::{CacheGeometry, Plane, geometry::CodecField};
use super::{
    KvCacheExtend, KvCacheLimit, LoadOptions, MemoryLimit, NativeModel, NativeResources,
    format::{Core, Memory, invalid},
};
use crate::{
    Result,
    startup::StartupProgress,
};

// Graphs are uploaded before sizing caches; leave room for driver bookkeeping
// and the execution streams and events created when the server starts.
pub(super) const HEADROOM_BYTES: u64 = 64 << 20;
/// Preferred shared KV capacity when automatically sizing an expert device pool.
pub const DEFAULT_KV_TARGET: u64 = 128 * 1024;

pub(super) fn preferred_kv_tokens(options: &LoadOptions, has_device_pool: bool) -> Option<u64> {
    match options.kv_cache_limit {
        KvCacheLimit::Tokens(tokens) => Some(tokens.get()),
        _ if has_device_pool && options.pool_vram_limit.is_none() => Some(DEFAULT_KV_TARGET),
        _ => None,
    }
}

/// Conservative allowance for CUDA context creation, module images, and graph runtime structures
/// when estimating pre-context device memory feasibility before `cuCtxCreate`.
pub(super) const PRE_CONTEXT_OVERHEAD_BYTES: u64 = 512 << 20;
/// Additional per-context device memory reserved on SM120 when a rank loads TMA (`CUtensorMap`)
/// kernels (~3.60 GiB, 2 MiB-aligned).
pub(super) const SM120_TMA_RESERVE_BYTES: u64 = 3688 << 20;
// Base per-rank device margin when `Execution.async_transfers` channels are present,
// covering Copy Engine/signal/replay streams, events, and driver bookkeeping beyond
// the 1/512 GPU page-table overhead of CUDA-registered pinned host pools.
const ASYNC_TRANSFER_DEVICE_MARGIN_BYTES: u64 = 256 << 20;

/// Estimated pre-context driver and module overhead on `architecture` before `cuCtxCreate`.
pub(super) fn pre_context_overhead_bytes(architecture: [i32; 2], uses_tma: bool) -> u64 {
    if architecture == [12, 0] && uses_tma {
        PRE_CONTEXT_OVERHEAD_BYTES + SM120_TMA_RESERVE_BYTES
    } else {
        PRE_CONTEXT_OVERHEAD_BYTES
    }
}

/// Bounds and alignment of one runtime-sized `Capacity::KV_PAGES` allocation on one rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPlaneBounds {
    pub name: String,
    pub unit_bytes: u64,
    pub alignment: u64,
    pub maximum: u64,
    pub pin_in_device: bool,
    /// One physical host-VMM allocation backs this plane's host tier for every local rank
    /// (see `replicated_kv_planes`).
    pub replicated: bool,
}

/// Negotiated `[rows, pages]` cache capacities and per-rank `memory_capacity`
/// binding addresses resolved during cache allocation. Callers publish these
/// bytes only after all payload readers have joined and payload relocations
/// have completed so a payload-backed binding cannot be overwritten by a late read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingCapacityPublication {
    pub targets: Vec<u64>,
    pub values: [u64; 2],
}

/// Host memory budgets planned during cache sizing so post-sizing setup stages
/// never exceed the device page-table headroom reserved for them.
pub(super) struct PlannedHostBudgets {
    pub offload_host: Option<u64>,
    pub max_sequence_pages: Option<NonZeroU64>,
    pub async_transfer_host_caps: Vec<u64>,
    pub capacity_publication: PendingCapacityPublication,
}

#[derive(Clone, Copy)]
pub(super) enum CacheSizingMode {
    Allocate,
    /// A pure budget calculation. An estimate can charge the code still to be uploaded.
    Probe {
        additional_device_bytes: u64,
    },
}

pub(super) enum CacheSizing {
    /// A local feasibility vote or a request to try fewer slots before mapping pools.
    CandidateFits(bool),
    Allocated(PlannedHostBudgets),
}

/// Per-host `(available, total)` host RAM for sizing discrete-GPU pinned `AsyncTransfer` host
/// pools after reserving `host_future` bytes for prefix-cache offload and vision input windows.
/// When `apply_reserve` is false (explicit `--pool-ram`), Selene's implicit service and
/// system reserves are omitted so the caller's reserve or byte ceiling is not double-subtracted.
pub(super) fn async_transfer_host_ram(host_future: u64, apply_reserve: bool) -> (u64, u64) {
    let total_host_ram = crate::async_transfer::worker::total_host_ram_bytes();
    match flare_selene::offload::host_pool_budget_and_total_with_reserve(
        host_future,
        apply_reserve,
    ) {
        Ok((available, total)) => {
            let effective_total = if total_host_ram > 0 {
                total.min(total_host_ram)
            } else {
                total
            };
            (available.min(effective_total), effective_total)
        }
        Err(_) => (0, total_host_ram),
    }
}

/// CUDA registrations are portable across contexts. Bound their shared host budget before
/// dividing it among ranks and reserving each channel's pinned bounce staging.
#[cfg(any(windows, test))]
fn wddm_host_budget(planned: u64, future: u64, non_local: Option<(u64, u64)>) -> u64 {
    match non_local {
        Some((budget, usage)) => planned.min(budget.saturating_sub(usage).saturating_sub(future)),
        None => planned,
    }
}

/// Raw host RAM snapshot in bytes, clamped to Linux cgroup v1 and v2 memory limits when present
/// and excluding Selene's implicit service/system reserves.
pub fn host_ram_bytes() -> Option<MemorySnapshot> {
    flare_selene::offload::host_pool_budget_and_total_with_reserve(0, false)
        .ok()
        .map(|(free, total)| MemorySnapshot { free, total })
}

/// Implicit host service and system reserve subtracted from an integrated GPU's unified DRAM when
/// no explicit `--memory-limit` is configured.
pub fn integrated_host_reserve_bytes(total: u64) -> u64 {
    host_reserve_bytes(total)
}

/// Per-rank memory reservations planned for declared `Execution.async_transfers` channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AsyncTransferBudget {
    /// Bytes deducted from the rank's device (or unified DRAM) cache budget before sizing
    /// `DEVICE_POOL` and KV caches.
    pub(super) device_reserve: u64,
    /// Host RAM (or unified DRAM) bytes reserved for `prepare_async_transfers` so prefix-cache
    /// offload and capture sizing do not double-spend the same physical memory.
    pub(super) host_reserve: u64,
    /// Host-pool ceiling forwarded to `NativeResources::prepare_async_transfers`.
    pub(super) host_cap: u64,
}

/// Compute device and host reservations from `(alignment, max_host_pool_bytes)` pairs.
pub(super) fn async_transfer_device_reserve_from_specs(
    channels: &[(u32, u64)],
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    if channels.is_empty() {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    }
    let total_bounce = channels.iter().fold(0u64, |acc, &(alignment, _)| {
        acc.saturating_add(
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(
                alignment,
                host_ram_total,
            ),
        )
    });
    let ranks = local_ranks.max(1) as u64;
    let cap = if integrated {
        match pool_ram_limit {
            None => 0,
            Some(limit) => {
                let fixed_cost = total_bounce
                    .saturating_add(total_bounce.div_ceil(512))
                    .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
                let max_host_dram = host_ram_available.saturating_sub(fixed_cost);
                let max_host_pool = ((u128::from(max_host_dram) * 512) / 513) as u64;
                limit
                    .cap_bytes(host_ram_available, host_ram_total)
                    .min(max_host_pool)
            }
        }
    } else {
        let host_bounce = total_bounce.saturating_mul(ranks);
        let max_host_pool = (host_ram_available / ranks).saturating_sub(total_bounce);
        match pool_ram_limit {
            Some(limit) => {
                let host_cap = match limit.0 {
                    MemoryLimit::Reserve(reserve) => host_ram_available
                        .saturating_sub(host_bounce)
                        .saturating_sub(reserve),
                    _ => limit.cap_bytes(host_ram_available, host_ram_total),
                };
                (host_cap / ranks).min(max_host_pool)
            }
            None => max_host_pool,
        }
    };
    let mut remaining = cap;
    let mut host_pools = 0u64;
    for &(_, max_host_pool_bytes) in channels {
        let host_pool = crate::async_transfer::resolve_pool_bytes(
            remaining,
            None,
            max_host_pool_bytes,
            2 << 20,
        );
        remaining = remaining.saturating_sub(host_pool);
        host_pools = host_pools.saturating_add(host_pool);
    }
    let pinned = host_pools.saturating_add(total_bounce);
    // On multi-GPU UVA processes with peer access enabled, pinning host memory creates GPU MMU
    // page-table entries across peer contexts; charge the aggregate host-pinned footprint.
    let page_tables = if integrated {
        pinned.div_ceil(512)
    } else {
        pinned.saturating_mul(ranks).div_ceil(512)
    };
    let device_reserve = if integrated {
        pinned
            .saturating_add(page_tables)
            .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    } else {
        page_tables.saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    };
    let host_reserve = if integrated { device_reserve } else { pinned };
    AsyncTransferBudget {
        device_reserve,
        host_reserve,
        host_cap: cap,
    }
}

/// Compute device and host reservations for one rank's declared `Execution.async_transfers`
/// channels.
fn async_transfer_device_reserve(
    core: &Core,
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    let Some(channels) = core
        .execution
        .as_ref()
        .map(|exec| exec.async_transfers.as_slice())
        .filter(|channels| !channels.is_empty())
    else {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    };
    let specs: Vec<(u32, u64)> = channels
        .iter()
        .map(|c| (c.alignment, c.max_host_pool_bytes))
        .collect();
    async_transfer_device_reserve_from_specs(
        &specs,
        host_ram_available,
        host_ram_total,
        local_ranks,
        pool_ram_limit,
        integrated,
    )
}

/// Validate cluster-agreed `DEVICE_POOL` byte sizes against local proposals, minimums, and alignments.
fn validate_agreed_device_pools(
    agreed: &[u64],
    local: &[u64],
    minimums: &[u64],
    alignments: &[u64],
) -> Result<()> {
    if agreed.len() != local.len()
        || agreed.len() != minimums.len()
        || agreed.len() != alignments.len()
    {
        return Err(invalid(
            "ranks agreed on a different number of device pools than this rank declared",
        ));
    }
    for (((&chosen, &max_local), &min_local), &align) in
        agreed.iter().zip(local).zip(minimums).zip(alignments)
    {
        if chosen < min_local {
            return Err(invalid(
                "ranks agreed on a device pool size below its required minimum",
            ));
        }
        if chosen > max_local {
            return Err(invalid(
                "ranks agreed on a device pool size this rank cannot back",
            ));
        }
        if align == 0 || chosen % align != 0 {
            return Err(invalid("ranks agreed on an unaligned device pool size"));
        }
    }
    Ok(())
}

/// Aligned minimum byte footprint required by all `Capacity::DEVICE_POOL` allocations on `core`.
pub(super) fn min_device_pool_bytes(core: &Core) -> Result<u64> {
    core.allocations
        .iter()
        .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 2).map(|s| (a, s)))
        .try_fold(0u64, |total, (a, s)| {
            let (min_bytes, _) = crate::core::schema::sizing_bounds_bytes(
                s.unit_bytes,
                s.minimum,
                s.maximum,
                a.alignment as u64,
            )
            .ok_or_else(|| invalid("device pool minimum extent overflow"))?;
            total
                .checked_add(min_bytes)
                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
        })
}
// A GPU that allocates from system memory (GB10, GA10B) shares it with the operating system and
// with the server's host allocations made after sizing: frontend workers, tokenizers and request
// buffers took about 1.4 GiB on a DGX Spark. Caches leave room for both beyond the reserve.
use flare_selene::offload::host_reserve_bytes;

#[cfg(any(unix, test))]
pub(super) fn shared_available(meminfo: &str, total: usize) -> Result<usize> {
    Ok(flare_selene::offload::available_memory(meminfo, total)?)
}

/// Reclaimable page-cache gap (`MemAvailable - MemFree`) above which a memory-limited
/// integrated-GPU `Plan cache` emits a stderr warning. Kept high (10 GiB) to avoid noisy
/// startup warnings when ordinary OS caching is present.
#[cfg(any(target_os = "linux", test))]
pub(super) const PAGE_CACHE_WARN_THRESHOLD: u64 = 10 << 30;
/// Reclaimable page-cache gap above which a failed integrated-GPU context-creation OOM
/// attaches a `drop_caches` hint. Lower than [`PAGE_CACHE_WARN_THRESHOLD`] (4 GiB) because
/// context creation has already failed and even a few GiB of cached pages can block it.
#[cfg(any(target_os = "linux", test))]
pub(super) const CTX_OOM_DROP_CACHES_THRESHOLD: u64 = 4 << 30;

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LinuxMemInfo {
    pub(super) free: u64,
    pub(super) available: u64,
    pub(super) cached: u64,
}

#[cfg(any(target_os = "linux", test))]
impl LinuxMemInfo {
    pub(super) fn parse(meminfo: &str) -> Option<Self> {
        let mut free = None;
        let mut available = None;
        let mut cached = None;
        for line in meminfo.lines() {
            let mut fields = line.split_whitespace();
            let Some(key) = fields.next() else {
                continue;
            };
            let target = match key {
                "MemFree:" => &mut free,
                "MemAvailable:" => &mut available,
                "Cached:" => &mut cached,
                _ => continue,
            };
            let kib = fields.next()?.parse::<u64>().ok()?;
            if fields.next()? != "kB" || fields.next().is_some() {
                return None;
            }
            *target = Some(kib.checked_mul(1024)?);
        }
        Some(Self {
            free: free?,
            available: available?,
            cached: cached?,
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn read() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        Self::parse(&text)
    }

    pub(super) fn reclaimable_gap(&self) -> u64 {
        self.available.saturating_sub(self.free)
    }

    pub(super) fn summary(&self) -> String {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        format!(
            "MemFree {:.2} GiB / MemAvailable {:.2} GiB / Cached {:.2} GiB",
            gib(self.free),
            gib(self.available),
            gib(self.cached),
        )
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn append_integrated_meminfo(
    summary: &mut String,
    meminfo: LinuxMemInfo,
    limited_by_memory: bool,
) -> Option<String> {
    summary.push_str(&format!(" · {}", meminfo.summary()));
    if limited_by_memory && meminfo.reclaimable_gap() > PAGE_CACHE_WARN_THRESHOLD {
        let gap_gib = meminfo.reclaimable_gap() as f64 / (1u64 << 30) as f64;
        Some(format!(
            "warning: integrated GPU KV cache is limited by memory while {gap_gib:.2} GiB is held in reclaimable Linux page cache; CUDA allocations may observe MemFree rather than MemAvailable",
        ))
    } else {
        None
    }
}

/// Minimum swapped process memory (`VmSwap`) that triggers a startup warning when
/// the process holds a nonzero Engram row cache.
#[cfg(any(target_os = "linux", test))]
pub(super) const ENGRAM_SWAP_WARN_THRESHOLD: u64 = 1 << 20;

/// Parse `VmSwap:` from Linux `/proc/<pid>/status` into bytes.
#[cfg(any(target_os = "linux", test))]
pub(super) fn parse_proc_status_vm_swap(status: &str) -> Option<u64> {
    for line in status.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() != Some("VmSwap:") {
            continue;
        }
        let kib = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" || fields.next().is_some() {
            return None;
        }
        return kib.checked_mul(1024);
    }
    None
}

#[cfg(target_os = "linux")]
pub(super) fn read_process_vm_swap() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_vm_swap(&status)
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn engram_swap_warning(
    vm_swap_bytes: u64,
    cache_bytes: u64,
    integrated: bool,
) -> Option<String> {
    if cache_bytes == 0 || vm_swap_bytes < ENGRAM_SWAP_WARN_THRESHOLD {
        return None;
    }
    let swap_mib = vm_swap_bytes as f64 / (1u64 << 20) as f64;
    let cache_mib = cache_bytes as f64 / (1u64 << 20) as f64;
    let hint = if integrated {
        "lower --embedding-table-cache-size or raise --memory-limit reserve"
    } else {
        "lower --embedding-table-cache-size"
    };
    Some(format!(
        "warning: {swap_mib:.0} MiB of process memory was swapped to disk while holding a {cache_mib:.0} MiB embedding row cache; row-cache lookups may stall on swap-in ({hint})",
    ))
}

/// Enrich a CUDA context-creation OOM error on a Linux integrated GPU with `/proc/meminfo`
/// details when the caller supplies `Some(meminfo)`.
#[cfg(any(target_os = "linux", test))]
pub(super) fn enrich_integrated_ctx_oom(
    mut error: crate::Error,
    meminfo: Option<LinuxMemInfo>,
) -> crate::Error {
    let Some(info) = meminfo else {
        return error;
    };
    if let crate::Error::Execution(crate::ExecutionError::Driver(ref mut cuda)) = error {
        cuda.description.push_str(&format!(" ({})", info.summary()));
        if info.reclaimable_gap() > CTX_OOM_DROP_CACHES_THRESHOLD {
            cuda.description.push_str(
                "; reclaimable Linux page cache may be blocking unified-memory context creation (try `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`)",
            );
        }
    }
    error
}

/// Memory this process can commit once every page file reaches its maximum size.
///
/// WDDM charges CUDA allocations on an integrated GPU, including the dedicated carveout,
/// against the system commit limit: CPU-visible RAM plus the page files. Windows grows a
/// system-managed page file on demand, so the current limit understates what serving can
/// commit; each page file's growth to its maximum size is added to the available commit.
#[cfg(windows)]
pub(super) fn commit_available() -> Result<u64> {
    use windows_sys::{
        Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS},
        Win32::System::SystemInformation::{
            GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
        },
    };
    const SYSTEM_PAGE_FILE_INFORMATION_EX: SYSTEM_INFORMATION_CLASS = 144;
    // SAFETY: each structure is zero-initialized with any required length before its call.
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) == 0 {
            return Err(std::io::Error::last_os_error().to_string().into());
        }
        let mut system: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut system);
        // Windows supports at most 16 page files; their entries and names fit in 16 KiB.
        let mut entries = vec![0u64; 2048];
        let mut returned = 0u32;
        let code = NtQuerySystemInformation(
            SYSTEM_PAGE_FILE_INFORMATION_EX,
            entries.as_mut_ptr().cast(),
            (entries.len() * size_of::<u64>()) as u32,
            &mut returned,
        );
        if code < 0 {
            return Err(format!(
                "NtQuerySystemInformation(SystemPageFileInformationEx) failed with NTSTATUS {:#010x}",
                code as u32
            )
            .into());
        }
        let returned = std::slice::from_raw_parts(
            entries.as_ptr().cast::<u8>(),
            (returned as usize).min(entries.len() * size_of::<u64>()),
        );
        Ok(status
            .ullAvailPageFile
            .saturating_add(page_file_growth(returned, u64::from(system.dwPageSize))))
    }
}

/// ntdll's SYSTEM_PAGEFILE_INFORMATION_EX, which reports sizes in pages.
#[cfg(windows)]
#[repr(C)]
struct PageFile {
    next_entry_offset: u32,
    total_size: u32,
    total_in_use: u32,
    peak_usage: u32,
    name: windows_sys::Win32::Foundation::UNICODE_STRING,
    minimum_size: u32,
    maximum_size: u32,
}

/// Bytes the page files in `entries` can still grow before reaching their maximum sizes.
#[cfg(windows)]
fn page_file_growth(entries: &[u8], page_bytes: u64) -> u64 {
    let (mut growth, mut offset) = (0u64, 0usize);
    while offset.saturating_add(size_of::<PageFile>()) <= entries.len() {
        // SAFETY: the entry lies within `entries`; unaligned reads accept any offset.
        let entry = unsafe { entries.as_ptr().add(offset).cast::<PageFile>().read_unaligned() };
        growth = growth.saturating_add(
            u64::from(entry.maximum_size.saturating_sub(entry.total_size)) * page_bytes,
        );
        if entry.next_entry_offset == 0 {
            break;
        }
        offset = offset.saturating_add(entry.next_entry_offset as usize);
    }
    growth
}

impl NativeResources {
    /// Memory the driver reports in total for the rank's device: on an integrated GPU, the
    /// system's memory.
    pub(super) unsafe fn total_memory(&self) -> Result<usize> {
        let (mut free, mut total) = (0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
        }
        Ok(total)
    }

    pub(super) unsafe fn available_memory(&self) -> Result<usize> {
        let (mut free, mut total, mut integrated) = (0, 0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
            self.driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (self.driver.device_attribute)(&mut integrated, 18, self.device),
            )?;
        }
        if integrated == 0 {
            Ok(free)
        } else {
            #[cfg(windows)]
            {
                // CUDA includes both the dedicated carveout and shared system memory, and
                // WDDM charges allocations from either against the system commit limit.
                Ok(free.min(total).min(commit_available()? as usize))
            }
            #[cfg(unix)]
            {
                let meminfo =
                    std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                shared_available(&meminfo, total)
            }
        }
    }
}

/// Transient VRAM headroom reserved on video-capable cores for per-clip NVENC sessions.
const NVENC_TRANSIENT_HEADROOM_BYTES: u64 = 256 << 20;

fn contract_declares_nvenc_video(contract: &crate::model::PreparedContract) -> bool {
    contract.graphs.iter().any(|graph| {
        graph
            .outputs
            .iter()
            .any(|output| output.kind == crate::model::contract::OutputKind::VideoNv12U8)
    })
}

pub(super) fn headroom(
    config: &serde_json::Value,
    contract: Option<&crate::model::PreparedContract>,
) -> Result<u64> {
    let reserve = config
        .get("reserve_bytes")
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| invalid("memory reserve must be a nonnegative integer"))
        })
        .transpose()?
        .unwrap_or(0);
    let nvenc_reserve = if contract.is_some_and(contract_declares_nvenc_video) {
        NVENC_TRANSIENT_HEADROOM_BYTES
    } else {
        0
    };
    reserve
        .checked_add(HEADROOM_BYTES)
        .and_then(|bytes| bytes.checked_add(nvenc_reserve))
        .ok_or_else(|| invalid("memory reserve overflows the device budget"))
}

/// Memory caches may use on one rank: free memory less the headroom, and on an integrated GPU
/// also the server's later host allocations and a twentieth of memory for the system when using
/// the default reserve. An explicit memory limit removes those implicit reserves.
fn budget(free: u64, total: u64, headroom: u64, integrated: bool, explicit_limit: bool) -> u64 {
    let host = if integrated && !explicit_limit {
        host_reserve_bytes(total)
    } else {
        0
    };
    free.saturating_sub(headroom.saturating_add(host))
}

/// Host memory available for prefix-cache offload on an integrated (unified-memory) GPU.
/// Honors an explicit `--memory-limit` directly without subtracting implicit service or
/// system reserves; otherwise applies the same scaled host reserve as [`budget`].
pub(super) fn integrated_offload_host_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    future: u64,
) -> u64 {
    match limit {
        None => flare_selene::offload::host_pool_budget_from(
            memory.free,
            memory.total,
            future,
            true,
        ),
        Some(MemoryLimit::Reserve(reserve)) => memory
            .free
            .min(memory.total)
            .saturating_sub(reserve)
            .saturating_sub(future),
        Some(limit) => {
            let physical = memory.free.min(memory.total).saturating_sub(future);
            match limit.occupied_bytes(memory.total) {
                Some(cap) => physical.min(cap.saturating_sub(loaded.saturating_add(future))),
                None => physical,
            }
        }
    }
}

/// Account for loaded storage and observed module/graph growth. The device observation is
/// taken before loading model resources; on integrated GPUs it includes host allocations too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemorySnapshot {
    pub free: u64,
    pub total: u64,
}

impl NativeResources {
    pub(super) unsafe fn memory_snapshot(&self) -> Result<MemorySnapshot> {
        // Keep raw system availability for consumption deltas. Clamping both observations
        // to CUDA's smaller total can hide driver/graph allocations while RAM is plentiful.
        #[cfg(unix)]
        let free = if self.integrated {
            let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
            shared_available(&info, usize::MAX)? as u64
        } else {
            unsafe { self.available_memory()? as u64 }
        };
        #[cfg(windows)]
        let free = unsafe { self.available_memory()? as u64 };
        Ok(MemorySnapshot {
            free,
            total: unsafe { self.total_memory()? as u64 },
        })
    }
}

pub(super) fn fixed_bytes(core: &Core, integrated: bool) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter(|a| {
            a.sizing.is_none()
                && (matches!(a.memory, Memory::Device)
                    || integrated && matches!(a.memory, Memory::MappedHost))
        })
        .try_fold(0u64, |total, a| {
            total
                .checked_add(a.nbytes as u64)
                .ok_or_else(|| invalid("fixed model memory overflows the device budget"))
        })
}

pub(super) fn limited_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    default_headroom: u64,
    integrated: bool,
    future: u64,
) -> Result<u64> {
    let headroom = match limit {
        None => default_headroom,
        Some(MemoryLimit::Reserve(reserve)) => reserve,
        Some(_) => 0,
    };
    let available = budget(
        memory.free.min(memory.total),
        memory.total,
        headroom,
        integrated,
        limit.is_some(),
    )
    .saturating_sub(future);
    let Some(cap) = limit.and_then(|limit| limit.occupied_bytes(memory.total)) else {
        return Ok(available);
    };
    let required = loaded
        .checked_add(future)
        .ok_or_else(|| invalid("loaded memory footprint overflows the device budget"))?;
    let remaining = cap.checked_sub(required).ok_or_else(|| invalid(format!(
        "memory limit is {cap} bytes, but loaded model resources require {required} bytes"
    )))?;
    Ok(available.min(remaining))
}

/// Token limits describe useful history. Draft-page offsets are storage required in addition
/// to that history, and depend on the selected graphs' actual page-table bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageLimit {
    pub(super) minimum: u64,
    pub(super) maximum: u64,
}

pub(super) fn max_sequence_pages(context: NonZeroU64, page_tokens: usize) -> Result<NonZeroU64> {
    let page_tokens = NonZeroU64::new(page_tokens as u64)
        .ok_or_else(|| invalid("model requires a positive cache page size"))?;
    Ok(NonZeroU64::new(context.get().div_ceil(page_tokens.get()))
        .expect("positive context divided by positive page size is non-zero"))
}

pub(super) fn execution_row_count(active: u64, width: u64) -> Result<u64> {
    active
        .checked_mul(width)
        .and_then(|rows| rows.checked_add(1))
        .filter(|&rows| rows < u32::MAX as u64)
        .ok_or_else(|| invalid("cache execution row capacity exceeds state slot IDs"))
}

pub(super) fn page_ceiling_for_draft(
    mode: KvCacheLimit,
    integrated: bool,
    context: u64,
    active: u64,
    page_tokens: u64,
    draft_page_offset: u64,
) -> Result<Option<PageLimit>> {
    match super::policy::resolve_kv_cache_limit(
        mode,
        false,
        integrated,
        context,
        active,
        page_tokens,
        draft_page_offset,
    )
    .map_err(invalid)?
    {
        super::policy::ResolvedKvLimit::ZeroKvNoop
        | super::policy::ResolvedKvLimit::Uncapped { .. } => Ok(None),
        super::policy::ResolvedKvLimit::Capped {
            minimum_pages,
            maximum_pages,
            ..
        } => Ok(Some(PageLimit {
            minimum: minimum_pages,
            maximum: maximum_pages,
        })),
    }
}

/// Parameters for computing the Online L0 device-VRAM KV page floor before sizing `DEVICE_POOL`.
#[derive(Clone, Copy, Debug)]
pub(super) struct OnlineL0Reserve {
    pub(super) extend: KvCacheExtend,
    pub(super) eligible: bool,
    pub(super) context: u64,
    pub(super) active: u64,
    pub(super) physical_page_tokens: u64,
    pub(super) logical_page_tokens: u64,
    pub(super) draft_page_offset: u64,
    pub(super) virtual_pages: u64,
    pub(super) ceiling: Option<PageLimit>,
}

/// Compute the Online L0 device-VRAM page floor reserved before sizing `Capacity::DEVICE_POOL`.
///
/// With `KvCacheExtend::Off` or when host-backed VMM extension is ineligible (integrated GPU,
/// unsupported driver, or zero available host RAM), preserves the existing `minimum_kv_pages`
/// floor. When online KV extension is eligible alongside `DEVICE_POOL`, reserves up to one full
/// prepared logical context (plus per-request draft pages), clamped to `virtual_pages` and any
/// explicit `ceiling`, so device pools do not starve the active VRAM working set down to 8,192
/// tokens per request.
pub(super) fn online_l0_reserve_pages(input: OnlineL0Reserve) -> Result<u64> {
    let minimum = minimum_kv_pages(input.active, input.physical_page_tokens, input.ceiling)?;
    if input.extend == KvCacheExtend::Off || !input.eligible {
        return Ok(minimum);
    }
    let context_pages = input
        .context
        .div_ceil(input.logical_page_tokens)
        .checked_add(
            input
                .draft_page_offset
                .checked_mul(input.active)
                .ok_or_else(|| invalid("online KV reserve overflows page capacity"))?,
        )
        .ok_or_else(|| invalid("online KV reserve overflows page capacity"))?;
    let cap = input
        .ceiling
        .map_or(input.virtual_pages, |limit| limit.maximum.min(input.virtual_pages));
    Ok(minimum.max(context_pages.min(cap)))
}

/// Total per-rank bytes per page across unpinned (host-spillable) `Capacity::KV_PAGES` planes.
pub(super) fn spillable_kv_bytes_per_page(cores: &[Core]) -> u64 {
    cores
        .iter()
        .map(|core| {
            core.allocations
                .iter()
                .filter_map(|a| {
                    a.sizing
                        .as_ref()
                        .filter(|s| s.capacity == 1 && !s.pin_in_device)
                })
                .fold(0u64, |acc, s| acc.saturating_add(s.unit_bytes))
        })
        .max()
        .unwrap_or(0)
}

/// Aggregate pinned host RAM wanted by discrete ranks' `Execution.async_transfers` (`HOST_POOL`).
pub(super) fn async_transfer_host_wanted_bytes(
    cores: &[Core],
    integrated: &[bool],
    host_ram_available: u64,
    host_ram_total: u64,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
) -> u64 {
    let discrete_ranks = integrated.iter().filter(|&&i| !i).count();
    if discrete_ranks == 0 {
        return 0;
    }
    cores
        .iter()
        .zip(integrated)
        .filter(|&(_, &is_int)| !is_int)
        .fold(0u64, |acc, (core, _)| {
            acc.saturating_add(
                async_transfer_device_reserve(
                    core,
                    host_ram_available,
                    host_ram_total,
                    discrete_ranks,
                    pool_ram_limit,
                    false,
                )
                .host_reserve,
            )
        })
}

/// Check whether every rank in `ranks` is discrete and supports host-backed CUDA VMM aligned to
/// every KV/state sizing allocation of `cores`.
pub(super) fn host_vmm_supported_for_cores(
    ranks: &[NativeResources],
    cores: &[Core],
    zero_kv: bool,
    extend: KvCacheExtend,
) -> bool {
    !zero_kv
        && extend != KvCacheExtend::Off
        && ranks.iter().zip(cores.iter()).all(|(rank, core)| {
            if rank.integrated {
                return false;
            }
            let Ok(Some((_, host_granularity))) =
                (unsafe { super::host::host_vmm_properties(&rank.driver, rank.device) })
            else {
                return false;
            };
            let gran = host_granularity as u64;
            core.allocations
                .iter()
                .filter(|a| {
                    a.sizing
                        .as_ref()
                        .is_some_and(|s| s.capacity == 0 || s.capacity == 1)
                })
                .all(|a| (a.alignment as u64) != 0 && (a.alignment as u64).is_multiple_of(gran))
        })
}

struct CollectedDevicePoolBounds {
    align: u64,
    per_rank: Vec<(u64, u64)>,
}

struct LocalDevicePools {
    sizes: Vec<u64>,
    alignments: Vec<u64>,
    minimums: Vec<u64>,
}

enum DevicePoolFitError {
    Insufficient {
        pool_name: String,
        min_pool: u64,
        chosen: u64,
    },
    Fatal(crate::Error),
}

fn collect_device_pool_bounds(
    cores: &[Core],
    device_pool_names: &[String],
) -> Result<Vec<CollectedDevicePoolBounds>> {
    let mut per_pool_bounds = Vec::with_capacity(device_pool_names.len());
    for pool_name in device_pool_names {
        let mut pool_align = 0u64;
        let mut per_rank = Vec::with_capacity(cores.len());
        for core in cores {
            let alloc = core
                .allocations
                .iter()
                .find(|a| a.name == *pool_name)
                .ok_or_else(|| invalid("rank lacks matching device pool allocation"))?;
            let sizing = alloc.sizing.as_ref().unwrap();
            let align = alloc.alignment as u64;
            if pool_align == 0 {
                pool_align = align;
            } else if pool_align != align {
                return Err(invalid("ranks disagree on device pool allocation alignment"));
            }
            let (min_pool, max_pool) = crate::core::schema::sizing_bounds_bytes(
                sizing.unit_bytes,
                sizing.minimum,
                sizing.maximum,
                align,
            )
            .ok_or_else(|| invalid("device pool extent overflow"))?;
            per_rank.push((min_pool, max_pool));
        }
        per_pool_bounds.push(CollectedDevicePoolBounds {
            align: pool_align,
            per_rank,
        });
    }
    Ok(per_pool_bounds)
}

#[allow(clippy::too_many_arguments)]
fn compute_preferred_kv_reserve(
    cores: &[Core],
    available: &[u64],
    min_pool_reserve: &[u64],
    min_kv_reserve: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    logical_page_tokens: u64,
    minimum_pages: u64,
    ceiling: Option<PageLimit>,
    preferred_tokens: Option<u64>,
    capture_cost: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Vec<u64>> {
    let Some(tokens) = preferred_tokens else {
        return Ok(min_kv_reserve.to_vec());
    };
    let budgets: Vec<_> = available
        .iter()
        .zip(min_pool_reserve)
        .map(|(avail, pools)| avail.saturating_sub(*pools))
        .collect();
    let maximum = tokens
        .div_ceil(logical_page_tokens.max(1))
        .min(ceiling.map_or(u64::MAX, |limit| limit.maximum))
        .max(minimum_pages);
    if budgets
        .iter()
        .zip(min_kv_reserve)
        .all(|(avail, min)| avail >= min)
    {
        preferred_kv_reserve(
            cores,
            &budgets,
            active,
            width,
            page_tokens,
            PageLimit {
                minimum: minimum_pages,
                maximum,
            },
            capture_cost,
        )
    } else {
        Ok(min_kv_reserve.to_vec())
    }
}

#[allow(clippy::too_many_arguments)]
fn size_local_device_pools(
    device_pool_names: &[String],
    per_pool_bounds: &[CollectedDevicePoolBounds],
    available: &[u64],
    device_totals: &[u64],
    min_kv_reserve: &[u64],
    preferred_reserve: &[u64],
    desired_l0_kv_reserve: Option<&[u64]>,
    pinned_tokens_floor: Option<&[u64]>,
    pool_vram_limit: Option<super::PoolMemoryLimit>,
) -> std::result::Result<LocalDevicePools, DevicePoolFitError> {
    let mut remaining_for_pools = available.to_vec();
    let mut sizes = Vec::with_capacity(device_pool_names.len());
    let mut alignments = Vec::with_capacity(device_pool_names.len());
    let mut minimums = Vec::with_capacity(device_pool_names.len());
    for (pool_idx, (pool_name, pool_bounds)) in
        device_pool_names.iter().zip(per_pool_bounds).enumerate()
    {
        let mut local_min = u64::MAX;
        let mut pool_min_bytes = 0u64;
        for (idx, &(min_pool, max_pool)) in pool_bounds.per_rank.iter().enumerate() {
            let later_min_pools: u64 =
                per_pool_bounds[pool_idx + 1..]
                    .iter()
                    .try_fold(0u64, |acc, later| {
                        acc.checked_add(later.per_rank[idx].0).ok_or_else(|| {
                            DevicePoolFitError::Fatal(invalid(
                                "minimum device pool footprint overflow",
                            ))
                        })
                    })?;
            pool_min_bytes = pool_min_bytes.max(min_pool);
            let mut kv_target = preferred_reserve[idx].max(min_kv_reserve[idx]);
            if let Some(desired_l0) = desired_l0_kv_reserve {
                // Bound L0 KV reserve above `min_kv_reserve` to at most half of surplus VRAM
                // so smaller discrete GPUs running pooled cores keep expert-cache capacity.
                let surplus = remaining_for_pools[idx]
                    .saturating_sub(min_pool.saturating_add(later_min_pools))
                    .saturating_sub(min_kv_reserve[idx]);
                let capped_l0 =
                    desired_l0[idx].min(min_kv_reserve[idx].saturating_add(surplus / 2));
                kv_target = kv_target.max(capped_l0);
            }
            if let Some(pinned) = pinned_tokens_floor {
                kv_target = kv_target.max(pinned[idx]);
            }
            let total = device_totals.get(idx).copied().unwrap_or(available[idx]);
            let chosen = size_device_pool_step(
                remaining_for_pools[idx],
                min_kv_reserve[idx],
                kv_target,
                later_min_pools,
                total,
                min_pool,
                max_pool,
                pool_bounds.align,
                pool_vram_limit,
            )
            .map_err(|chosen| DevicePoolFitError::Insufficient {
                pool_name: pool_name.clone(),
                min_pool,
                chosen,
            })?;
            local_min = local_min.min(chosen);
        }
        if local_min == u64::MAX {
            local_min = 0;
        }
        for rem in &mut remaining_for_pools {
            *rem = rem.saturating_sub(local_min);
        }
        sizes.push(local_min);
        alignments.push(pool_bounds.align);
        minimums.push(pool_min_bytes);
    }
    Ok(LocalDevicePools {
        sizes,
        alignments,
        minimums,
    })
}

/// Estimate post-pool per-rank device VRAM KV page capacity after unspilled `async_transfers`
/// device reserves and `Capacity::DEVICE_POOL` growth (under `preferred_kv_tokens` and
/// `pool_vram_limit`), so guarded `KvCacheExtend::Auto` and the discrete host-RAM waterfall
/// evaluate the actual post-pool device KV capacity rather than pre-pool VRAM.
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_post_pool_vram_kv_pages(
    cores: &[Core],
    available: &[u64],
    device_totals: &[u64],
    integrated: &[bool],
    active: u64,
    width: u64,
    page_tokens: u64,
    logical_page_tokens: u64,
    minimum_pages: u64,
    ceiling: Option<PageLimit>,
    discrete_host_avail: u64,
    host_ram_total: u64,
    options: &LoadOptions,
) -> Result<u64> {
    if cores.is_empty() || available.len() != cores.len() || integrated.len() != cores.len() {
        return Ok(0);
    }
    let mut est_avail = available.to_vec();
    let mut device_pool_names: Vec<String> = cores[0]
        .allocations
        .iter()
        .filter(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 2))
        .map(|a| a.name.clone())
        .collect();
    device_pool_names.sort();
    let has_async_transfers = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|exec| !exec.async_transfers.is_empty())
    });
    let execution_rows = 1 + active.saturating_mul(width);
    let min_kv_reserve = if has_async_transfers || !device_pool_names.is_empty() {
        let mut reserve_vec = Vec::with_capacity(cores.len());
        for core in cores.iter() {
            let req = row_backing_bytes(core, execution_rows)?
                .checked_add(bytes(core, 1, minimum_pages)?)
                .ok_or_else(|| invalid("minimum cache footprint overflow"))?;
            reserve_vec.push(req);
        }
        reserve_vec
    } else {
        Vec::new()
    };
    let min_pool_reserve = if has_async_transfers || !device_pool_names.is_empty() {
        cores
            .iter()
            .map(min_device_pool_bytes)
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    if has_async_transfers {
        let discrete_ranks = integrated.iter().filter(|&&i| !i).count();
        for (idx, ((avail, &is_int), core)) in est_avail
            .iter_mut()
            .zip(integrated.iter())
            .zip(cores.iter())
            .enumerate()
        {
            let (ram_avail, local_ranks) = if is_int {
                (
                    avail.saturating_sub(
                        min_kv_reserve[idx].saturating_add(min_pool_reserve[idx]),
                    ),
                    1,
                )
            } else {
                (discrete_host_avail, discrete_ranks)
            };
            let planned = async_transfer_device_reserve(
                core,
                ram_avail,
                host_ram_total,
                local_ranks,
                options.pool_ram_limit,
                is_int,
            );
            *avail = avail.saturating_sub(planned.device_reserve);
        }
    }
    if !device_pool_names.is_empty() {
        let Ok(per_pool_bounds) = collect_device_pool_bounds(cores, &device_pool_names) else {
            return Ok(0);
        };
        let preferred_tokens = preferred_kv_tokens(options, true);
        let preferred_reserve = compute_preferred_kv_reserve(
            cores,
            &est_avail,
            &min_pool_reserve,
            &min_kv_reserve,
            active,
            width,
            page_tokens,
            logical_page_tokens,
            minimum_pages,
            ceiling,
            preferred_tokens,
            |_, _| Some(0),
        )
        .unwrap_or_else(|_| min_kv_reserve.clone());
        let Ok(pools) = size_local_device_pools(
            &device_pool_names,
            &per_pool_bounds,
            &est_avail,
            device_totals,
            &min_kv_reserve,
            &preferred_reserve,
            None,
            None,
            options.pool_vram_limit,
        ) else {
            return Ok(0);
        };
        let total_pools: u64 = pools
            .sizes
            .iter()
            .fold(0u64, |acc, &pool| acc.saturating_add(pool));
        for avail in &mut est_avail {
            *avail = avail.saturating_sub(total_pools);
        }
    }
    Ok(
        capacities(cores, &est_avail, active, width, page_tokens, ceiling, |_, _| Some(0))
            .map(|(_, pages, _)| pages)
            .unwrap_or(0),
    )
}

/// Returns true when at least one `Capacity::KV_PAGES` allocation can spill past `device_pages`
/// into host-backed CUDA VMM (i.e. is not marked `pin_in_device`).
pub(super) fn has_spillable_kv_plane(cores: &[Core]) -> bool {
    cores.iter().any(|core| {
        core.allocations.iter().any(|a| {
            a.sizing
                .as_ref()
                .is_some_and(|s| s.capacity == 1 && !s.pin_in_device)
        })
    })
}

/// One rank allocation as examined by [`replicated_kv_planes`].
pub(super) struct ReplicationAllocation<'a> {
    pub(super) name: &'a str,
    pub(super) device: bool,
    pub(super) alignment: u64,
    pub(super) sizing: Option<&'a super::protobuf::wire::Sizing>,
}

/// One history region binding as examined by [`replicated_kv_planes`].
pub(super) struct ReplicationRegion<'a> {
    pub(super) buffer: &'a str,
    pub(super) offset: u64,
    pub(super) stride: u64,
    pub(super) nbytes: u64,
    /// The region is a paged KV or latent region marked `replicated`.
    pub(super) paged_replicated: bool,
}

/// Identify unpinned `Capacity::KV_PAGES` allocations eligible for cross-rank shared physical
/// host-VMM backing across local TP ranks; see [`replicated_kv_planes`].
pub(super) fn replicated_kv_allocations(
    cores: &[Core],
    contract: &crate::model::PreparedContract,
) -> std::collections::HashSet<String> {
    let ranks: Vec<_> = cores
        .iter()
        .map(|core| {
            let allocations = core
                .allocations
                .iter()
                .map(|a| ReplicationAllocation {
                    name: &a.name,
                    device: a.memory == Memory::Device,
                    alignment: a.alignment as u64,
                    sizing: a.sizing.as_ref(),
                })
                .collect();
            (allocations, core.execution.as_ref())
        })
        .collect();
    let regions: Vec<_> = contract
        .cache
        .regions
        .iter()
        .map(|r| ReplicationRegion {
            buffer: &r.storage.buffer,
            offset: r.storage.offset as u64,
            stride: r.storage.stride as u64,
            nbytes: r.storage.nbytes as u64,
            paged_replicated: r.replicated
                && matches!(
                    r.kind,
                    crate::model::contract::HistoryKind::PagedKeyValue
                        | crate::model::contract::HistoryKind::PagedLatent
                ),
        })
        .collect();
    replicated_kv_planes(&ranks, &regions)
}

/// Identify unpinned `Capacity::KV_PAGES` allocations whose host-VMM tier can share one physical
/// allocation across the given ranks. Serving allocation and pre-context deployment selection
/// both apply this rule.
///
/// An allocation qualifies only when there is more than one rank, `!sizing.pin_in_device`,
/// every rank declares symmetric device allocation geometry and identical `execution.buffers`
/// bindings onto that allocation, and every bound history region is a paged KV/latent region
/// explicitly marked `replicated`, together covering the whole page stride.
pub(super) fn replicated_kv_planes(
    ranks: &[(
        Vec<ReplicationAllocation<'_>>,
        Option<&super::protobuf::wire::Execution>,
    )],
    regions: &[ReplicationRegion<'_>],
) -> std::collections::HashSet<String> {
    let mut replicated = std::collections::HashSet::new();
    if ranks.len() <= 1 {
        return replicated;
    }
    let Some((first_allocations, Some(first_exec))) = ranks.first() else {
        return replicated;
    };
    fn bound_buffers<'a>(
        exec: &'a super::protobuf::wire::Execution,
        alloc_name: &str,
    ) -> Vec<(&'a str, u64, u64, &'a str, &'a [u64], &'a [u64])> {
        let mut list: Vec<_> = exec
            .buffers
            .iter()
            .filter_map(|b| {
                let reference = b.reference.as_ref()?;
                (reference.allocation == alloc_name).then_some((
                    b.name.as_str(),
                    reference.offset,
                    b.nbytes,
                    b.dtype.as_str(),
                    b.shape.as_slice(),
                    b.strides.as_slice(),
                ))
            })
            .collect();
        list.sort_unstable();
        list
    }
    for alloc in first_allocations {
        let Some(sizing) = alloc.sizing.filter(|s| s.capacity == 1 && !s.pin_in_device) else {
            continue;
        };
        if !alloc.device {
            continue;
        }
        let first_buffers = bound_buffers(first_exec, alloc.name);
        if first_buffers.is_empty() || sizing.unit_bytes == 0 {
            continue;
        }
        // Prove every buffer bound to `alloc` belongs exclusively to replicated paged KV/latent
        // history regions and that those regions cover the entire `[0, sizing.unit_bytes)` page
        // without unadvertised rank-private bytes sharing the same plane.
        let mut covered: Vec<(u64, u64)> = Vec::new();
        let mut all_buffers_replicated = true;
        for &(buf_name, buf_offset, _buf_nbytes, _dtype, _shape, _strides) in &first_buffers {
            let matching: Vec<_> = regions.iter().filter(|r| r.buffer == buf_name).collect();
            if matching.is_empty() {
                all_buffers_replicated = false;
                break;
            }
            for r in matching {
                let start = buf_offset.checked_add(r.offset);
                let end = start.and_then(|s| s.checked_add(r.nbytes));
                if !r.paged_replicated
                    || r.nbytes == 0
                    || r.stride != sizing.unit_bytes
                    || !end.is_some_and(|e| e <= sizing.unit_bytes)
                {
                    all_buffers_replicated = false;
                    break;
                }
                covered.push((start.unwrap(), end.unwrap()));
            }
            if !all_buffers_replicated {
                break;
            }
        }
        if !all_buffers_replicated || covered.is_empty() {
            continue;
        }
        covered.sort_unstable();
        let mut union_end = 0u64;
        for (start, end) in covered {
            if start > union_end {
                break;
            }
            union_end = union_end.max(end);
        }
        if union_end != sizing.unit_bytes {
            continue;
        }
        let symmetric = ranks[1..].iter().all(|(peer_allocations, peer_exec)| {
            let alloc_matches = peer_allocations.iter().any(|pa| {
                pa.name == alloc.name
                    && pa.device
                    && pa.alignment == alloc.alignment
                    && pa.sizing.is_some_and(|ps| {
                        ps.capacity == 1
                            && !ps.pin_in_device
                            && ps.unit_bytes == sizing.unit_bytes
                            && ps.maximum == sizing.maximum
                    })
            });
            let buffers_match =
                peer_exec.is_some_and(|pe| bound_buffers(pe, alloc.name) == first_buffers);
            alloc_matches && buffers_match
        });
        if symmetric {
            replicated.insert(alloc.name.to_owned());
        }
    }
    replicated
}

/// Split exact physical host-VMM bytes required for KV pages `[device_pages, total_pages)`
/// into `(replicated_plane_bytes, per_rank_plane_bytes)`, matching `Layout::split_host_tier_with_pins`.
pub(super) fn host_tier_kv_bytes_breakdown(
    core: &Core,
    replicated_allocs: &std::collections::HashSet<String>,
    device_pages: u64,
    total_pages: u64,
) -> Result<(u64, u64)> {
    if total_pages <= device_pages {
        return Ok((0, 0));
    }
    core.allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 1 && !s.pin_in_device)
                .map(|s| (a, s))
        })
        .try_fold((0u64, 0u64), |(rep, per_rank), (a, s)| {
            let align = a.alignment as u64;
            let device_end = aligned_plane_bytes(device_pages, s.unit_bytes, align, s.maximum)?;
            let full_end = aligned_plane_bytes(total_pages, s.unit_bytes, align, s.maximum)?;
            let delta = full_end.saturating_sub(device_end);
            if replicated_allocs.contains(&a.name) {
                Ok((
                    rep.checked_add(delta)
                        .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?,
                    per_rank,
                ))
            } else {
                Ok((
                    rep,
                    per_rank
                        .checked_add(delta)
                        .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?,
                ))
            }
        })
}

/// Compute `(cluster_host_bytes, peak_per_rank_host_bytes)` for KV pages `[dev_pages, total_pages)`
/// using exact `Layout::new` + `split_host_tier_with_pins` placement so `#970` pinned-device
/// snapshot aliases, snapshot-aliased host chunks, and cross-rank chunk-boundary fallbacks are
/// budgeted identically to `plan_shared_host_chunks`.
pub(super) fn cluster_and_per_rank_host_tier_bytes(
    cores: &[Core],
    replicated_allocs: &std::collections::HashSet<String>,
    execution: u64,
    dev_pages: u64,
    total_pages: u64,
    ranks: u64,
) -> Result<(u64, u64)> {
    let ranks = ranks.max(1);
    let mut peak_per_rank = 0u64;
    for core in cores {
        let (rep, non_rep) =
            host_tier_kv_bytes_breakdown(core, replicated_allocs, dev_pages, total_pages)?;
        peak_per_rank = peak_per_rank.max(
            rep.checked_add(non_rep)
                .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?,
        );
    }
    if total_pages <= dev_pages || ranks <= 1 || replicated_allocs.is_empty() || cores.is_empty() {
        let cluster = peak_per_rank
            .checked_mul(ranks)
            .ok_or_else(|| invalid("host-tiered KV cache size overflow"))?;
        return Ok((cluster, peak_per_rank));
    }

    let total_cached = snapshot_rows_for_pages(cores, execution, total_pages)?;
    let total_rows = execution
        .checked_add(total_cached)
        .ok_or_else(|| invalid("continuation row count overflow"))?;
    let mut geometries = Vec::with_capacity(cores.len());
    let mut layouts = Vec::with_capacity(cores.len());
    for core in cores {
        let g = cache_geometry(core, 1, total_rows, total_pages, None)?;
        let alignment = |name: &str| {
            core.allocations
                .iter()
                .find(|a| a.name == name)
                .map_or(1u64, |a| (a.alignment as u64).max(1))
        };
        let plane_aligns: Vec<u64> = g.planes.iter().map(|p| alignment(&p.name)).collect();
        let mut layout =
            super::cache_memory::Layout::new(&g, execution, &plane_aligns, alignment(&g.row.name))?;
        let pinned = super::cache_memory::pinned_kv_planes(core, &g)?;
        layout.split_host_tier_with_pins(&g, dev_pages, &pinned)?;
        geometries.push(g);
        layouts.push(layout);
    }

    let exact_cluster = super::cache_memory::planned_physical_host_bytes(
        &geometries,
        &layouts,
        replicated_allocs,
        ranks,
    )?;
    Ok((exact_cluster, peak_per_rank))
}

/// Exact physical host-VMM bytes required for KV pages `[device_pages, total_pages)` across
/// every unpinned `Capacity::KV_PAGES` allocation of `core`, matching `Layout::split_host_tier_with_pins`.
pub(super) fn host_tier_kv_bytes(
    core: &Core,
    device_pages: u64,
    total_pages: u64,
) -> Result<u64> {
    let empty = std::collections::HashSet::new();
    let (_, total) = host_tier_kv_bytes_breakdown(core, &empty, device_pages, total_pages)?;
    Ok(total)
}

/// Exact physical device-VRAM bytes required for all `Capacity::KV_PAGES` allocations of `core`
/// when pinned planes stay device-resident across `[0, total_pages)` and unpinned planes stay
/// device-resident across `[0, device_pages)`.
pub(super) fn device_tier_kv_bytes(
    core: &Core,
    device_pages: u64,
    total_pages: u64,
) -> Result<u64> {
    let clamped = device_pages.min(total_pages);
    core.allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 1)
                .map(|s| (a, s))
        })
        .try_fold(0u64, |total, (a, s)| {
            let units = if s.pin_in_device { total_pages } else { clamped };
            let size = aligned_plane_bytes(units, s.unit_bytes, a.alignment as u64, s.maximum)?;
            total
                .checked_add(size)
                .ok_or_else(|| invalid("device-tiered KV cache size overflow"))
        })
}

/// Additional physical device-VRAM bytes required by `pin_in_device` KV planes across
/// `[device_pages, total_pages)`.
pub(super) fn pinned_device_extra_kv_bytes(
    core: &Core,
    device_pages: u64,
    total_pages: u64,
) -> Result<u64> {
    if total_pages <= device_pages {
        return Ok(0);
    }
    core.allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 1 && s.pin_in_device)
                .map(|s| (a, s))
        })
        .try_fold(0u64, |total, (a, s)| {
            let align = a.alignment as u64;
            let device_end = aligned_plane_bytes(device_pages, s.unit_bytes, align, s.maximum)?;
            let full_end = aligned_plane_bytes(total_pages, s.unit_bytes, align, s.maximum)?;
            total
                .checked_add(full_end.saturating_sub(device_end))
                .ok_or_else(|| invalid("pinned device KV cache size overflow"))
        })
}

/// Maximum shared snapshot rows aliasable onto `total_pages` of KV backing across `cores`.
fn snapshot_rows_for_pages(cores: &[Core], execution: u64, total_pages: u64) -> Result<u64> {
    let mut cached = u32::MAX as u64 - execution;
    for core in cores {
        let row = core
            .allocations
            .iter()
            .find(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 0))
            .ok_or_else(|| invalid("model requires continuation-row allocation"))?;
        let row_sizing = row.sizing.as_ref().unwrap();
        if row_sizing.maximum < execution {
            return Err(invalid(
                "continuation virtual extent cannot hold execution state and prefix cache",
            ));
        }
        cached = cached.min(row_sizing.maximum - execution);
        let unit = row_sizing.unit_bytes;
        let planes: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| {
                a.sizing
                    .as_ref()
                    .filter(|s| s.capacity == 1)
                    .map(|s| (a, s))
            })
            .collect();
        let largest = planes.iter().map(|(_, s)| s.unit_bytes).max().unwrap();
        let largest_count = planes
            .iter()
            .filter(|(_, s)| s.unit_bytes == largest)
            .count() as u64;
        let page: u64 = planes.iter().map(|(_, s)| s.unit_bytes).sum();
        let borrowed: u64 = planes
            .iter()
            .filter(|(a, s)| {
                super::cache_memory::alias_plane(
                    s.unit_bytes,
                    largest,
                    largest_count,
                    unit,
                    page,
                    a.alignment as u64,
                )
            })
            .map(|(a, s)| {
                (total_pages * s.unit_bytes).div_ceil(a.alignment as u64) * a.alignment as u64
            })
            .sum();
        let mapped = bytes(core, 0, execution)? + borrowed;
        cached = cached.min(mapped / unit - execution);
        while cached > 0 && bytes(core, 0, execution + cached)? > mapped {
            cached -= 1;
        }
    }
    Ok(cached)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostKvPlan {
    pub(super) device_pages: u64,
    pub(super) host_pages: u64,
    pub(super) total_rows: u64,
    pub(super) host_bytes_per_rank: u64,
    /// Total physical host RAM required across all local ranks (`1x` for unaliased replicated
    /// host KV planes plus `local_ranks`x for sharded or snapshot-aliased host KV chunks).
    pub(super) cluster_host_bytes: u64,
    pub(super) device_page_table_bytes: u64,
    pub(super) limiting: Option<&'static str>,
}

/// Per-cluster worst-case host-VMM page-table load onto any single importing GPU.
///
/// Each destination GPU entry stores `(kv_owners, row_alias_caps)` where:
/// - `kv_owners` is the number of owner ranks whose spillable KV planes map onto that GPU.
/// - `row_alias_caps` contains, for each owner rank whose `STATE_ROWS` allocation maps onto that
///   GPU and owns at least one spillable `alias_plane`-eligible KV plane with
///   `row.maximum > execution`, the maximum aliasable snapshot byte span
///   `align(row.maximum * row.unit_bytes) - align(execution * row.unit_bytes)`.
///
/// For any per-rank host KV backing `peak_host_kv`, the GPU page-table VRAM overhead is bounded by
/// `ceil(max_dev(kv_owners * peak_host_kv + sum(peak_host_kv.min(cap))) / 256)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HostPtBudget {
    per_dev_loads: Vec<(u64, Vec<u64>)>,
}

impl HostPtBudget {
    pub(super) fn uniform(kv_readers: u64) -> Self {
        Self {
            per_dev_loads: vec![(kv_readers.max(1), Vec::new())],
        }
    }

    pub(super) fn pt_bytes(&self, peak_host_kv: u64) -> u64 {
        if peak_host_kv == 0 {
            return 0;
        }
        let max_mapped = self
            .per_dev_loads
            .iter()
            .map(|(kv_owners, row_caps)| {
                let kv_bytes = peak_host_kv.saturating_mul(*kv_owners);
                let row_bytes = row_caps
                    .iter()
                    .fold(0u64, |acc, &cap| acc.saturating_add(peak_host_kv.min(cap)));
                kv_bytes.saturating_add(row_bytes)
            })
            .max()
            .unwrap_or(peak_host_kv);
        max_mapped.div_ceil(256)
    }

    fn max_slope(&self) -> u64 {
        self.per_dev_loads
            .iter()
            .map(|(kv_owners, row_caps)| kv_owners.saturating_add(row_caps.len() as u64))
            .max()
            .unwrap_or(1)
            .max(1)
    }

}

/// Compute the per-GPU incoming host-VMM page-table budget across spillable KV planes and
/// eligible continuation-row snapshot aliases.
fn incoming_host_pt_budget(
    ranks: &[NativeResources],
    cores: &[Core],
    execution: u64,
) -> HostPtBudget {
    let rank_maps: Vec<(i32, &std::collections::HashMap<u64, Vec<(usize, i32)>>)> = ranks
        .iter()
        .map(|rank| (rank.device, &rank.peer_readers))
        .collect();
    incoming_host_pt_budget_from_maps(&rank_maps, cores, execution)
}

fn incoming_host_pt_budget_from_maps(
    ranks: &[(i32, &std::collections::HashMap<u64, Vec<(usize, i32)>>)],
    cores: &[Core],
    execution: u64,
) -> HostPtBudget {
    let mut kv_owners_by_dev: std::collections::HashMap<i32, std::collections::HashSet<usize>> =
        std::collections::HashMap::new();
    let mut row_caps_by_dev: std::collections::HashMap<
        i32,
        std::collections::HashMap<usize, u64>,
    > = std::collections::HashMap::new();
    for (owner_idx, (&(owner_dev, peer_readers), core)) in
        ranks.iter().zip(cores.iter()).enumerate()
    {
        let mut largest_kv = 0u64;
        let mut page_bytes = 0u64;
        for alloc in &core.allocations {
            if let Some(sizing) = alloc.sizing.as_ref().filter(|s| s.capacity == 1) {
                largest_kv = largest_kv.max(sizing.unit_bytes);
                page_bytes = page_bytes.saturating_add(sizing.unit_bytes);
            }
        }
        let largest_count = core
            .allocations
            .iter()
            .filter(|a| {
                a.sizing
                    .as_ref()
                    .is_some_and(|s| s.capacity == 1 && s.unit_bytes == largest_kv)
            })
            .count() as u64;

        for alloc in &core.allocations {
            let Some(sizing) = alloc.sizing.as_ref() else {
                continue;
            };
            let mapped_devs = || -> Vec<i32> {
                alloc
                    .address
                    .and_then(|addr| peer_readers.get(&addr))
                    .map(|readers| readers.iter().map(|&(_, dev)| dev).collect())
                    .filter(|v: &Vec<i32>| !v.is_empty())
                    .unwrap_or_else(|| vec![owner_dev])
            };
            if sizing.capacity == 1 && !sizing.pin_in_device {
                for dev in mapped_devs() {
                    kv_owners_by_dev.entry(dev).or_default().insert(owner_idx);
                }
            } else if sizing.capacity == 0 && sizing.maximum > execution && largest_kv > 0 {
                let row_align = (alloc.alignment as u64).max(1);
                let row_bytes = sizing.unit_bytes;
                let has_eligible_spillable = core.allocations.iter().any(|a| {
                    a.sizing.as_ref().is_some_and(|s| {
                        s.capacity == 1
                            && !s.pin_in_device
                            && super::cache_memory::alias_plane(
                                s.unit_bytes,
                                largest_kv,
                                largest_count,
                                row_bytes,
                                page_bytes,
                                row_align,
                            )
                    })
                });
                if !has_eligible_spillable {
                    continue;
                }
                let fixed_bytes = execution
                    .saturating_mul(row_bytes)
                    .div_ceil(row_align)
                    .saturating_mul(row_align);
                let row_end = sizing
                    .maximum
                    .saturating_mul(row_bytes)
                    .div_ceil(row_align)
                    .saturating_mul(row_align);
                let max_alias_bytes = row_end.saturating_sub(fixed_bytes);
                if max_alias_bytes == 0 {
                    continue;
                }
                for dev in mapped_devs() {
                    let entry = row_caps_by_dev
                        .entry(dev)
                        .or_default()
                        .entry(owner_idx)
                        .or_insert(0);
                    *entry = entry.saturating_add(max_alias_bytes);
                }
            }
        }
    }
    let all_devs: std::collections::HashSet<i32> = kv_owners_by_dev
        .keys()
        .chain(row_caps_by_dev.keys())
        .copied()
        .collect();
    if all_devs.is_empty() {
        return HostPtBudget::uniform(1);
    }
    let per_dev_loads = all_devs
        .into_iter()
        .map(|dev| {
            let kv = kv_owners_by_dev.get(&dev).map_or(0, |s| s.len() as u64);
            let rows = row_caps_by_dev
                .get(&dev)
                .map(|m| m.values().copied().collect())
                .unwrap_or_default();
            (kv, rows)
        })
        .collect();
    HostPtBudget { per_dev_loads }
}

/// Maximum spillable device page count `d in [minimum_pages, max_device_cap.min(total_pages)]`
/// that fits every rank's VRAM budget when pinned KV planes remain device-resident across
/// `[0, total_pages)` and unpinned KV planes spill `[d, total_pages)` to host-backed CUDA VMM.
///
/// Charges the cross-rank peak host page-table overhead conservatively to every rank (covering
/// asymmetric per-rank pinning and peer imports) and budgets capture growth at `total_pages`.
/// Uses greatest-fixed-point iteration starting from `hi_bound`: for any fixed page-table
/// reserve `pt`, device VRAM demand is monotonically non-decreasing in `d`, and `pt(d)` is
/// monotonically non-increasing in `d`, so the monotone operator `F(d)` descends to the exact
/// greatest feasible `d` for any `pt_readers` value (including `pt_readers >= 256`) and any
/// asymmetric per-rank pinning configuration.
#[derive(Clone, Copy, Debug)]
struct DevicePageSolveParams<'a> {
    execution: u64,
    minimum_pages: u64,
    total_pages: u64,
    max_device_cap: u64,
    host_pt_budget: &'a HostPtBudget,
}

fn max_device_pages_for_total(
    cores: &[Core],
    available: &[u64],
    params: DevicePageSolveParams<'_>,
    capture_reserve: &impl Fn(usize, u64) -> Option<u64>,
) -> Result<Option<u64>> {
    let DevicePageSolveParams {
        execution,
        minimum_pages,
        total_pages,
        max_device_cap,
        host_pt_budget,
    } = params;
    let hi_bound = max_device_cap.min(total_pages);
    if minimum_pages > hi_bound {
        return Ok(None);
    }
    let mut fixed_per_rank = Vec::with_capacity(cores.len());
    for (rank, core) in cores.iter().enumerate() {
        let Some(cap_bytes) = capture_reserve(rank, total_pages) else {
            return Ok(None);
        };
        let row_bytes = row_backing_bytes(core, execution)?;
        let base = row_bytes
            .checked_add(cap_bytes)
            .ok_or_else(|| invalid("cache footprint overflow"))?;
        fixed_per_rank.push(base);
    }
    let peak_pt_bytes = |dev_pages: u64| -> Result<u64> {
        let mut peak_host = 0u64;
        for core in cores {
            peak_host = peak_host.max(host_tier_kv_bytes(core, dev_pages, total_pages)?);
        }
        Ok(host_pt_budget.pt_bytes(peak_host))
    };
    let max_d_for_fixed_pt = |pt_bytes: u64, upper: u64| -> Result<Option<u64>> {
        let mut best = upper;
        for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
            let base = fixed_per_rank[rank]
                .checked_add(pt_bytes)
                .ok_or_else(|| invalid("cache footprint overflow"))?;
            let fits = |d: u64| -> Result<bool> {
                let dev_kv = device_tier_kv_bytes(core, d, total_pages)?;
                let need = base
                    .checked_add(dev_kv)
                    .ok_or_else(|| invalid("cache footprint overflow"))?;
                Ok(need <= budget)
            };
            if !fits(minimum_pages)? {
                return Ok(None);
            }
            let mut lo = minimum_pages;
            let mut hi = best;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if fits(mid)? {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            best = best.min(lo);
        }
        Ok(Some(best))
    };

    let all_ranks_fit = |dev_pages: u64| -> Result<bool> {
        let pt_bytes = peak_pt_bytes(dev_pages)?;
        for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
            let dev_kv = device_tier_kv_bytes(core, dev_pages, total_pages)?;
            let need = fixed_per_rank[rank]
                .checked_add(pt_bytes)
                .and_then(|n| n.checked_add(dev_kv))
                .ok_or_else(|| invalid("cache footprint overflow"))?;
            if need > budget {
                return Ok(false);
            }
        }
        Ok(true)
    };

    // Check whether every rank has identical spillable KV plane geometry (all single-GPU and
    // symmetric TP cores). For symmetric spillable geometry, `dev_kv(d) + host_kv(d)` is constant:
    // - When `pt_readers <= 255`, `dev_kv(d) + ceil(host_kv(d) * pt_readers / 256)` is strictly
    //   non-decreasing in `d` across every granule step, so binary search on `all_ranks_fit` is
    //   exact in O(log d).
    // - When `pt_readers >= 256`, `dev_kv(d) + pt(d)` is non-increasing in `d`, so `hi_bound`
    //   achieves the minimum VRAM demand and infeasible targets are rejected in O(1).
    let spill_sig = |core: &Core| -> Vec<(u64, u64, u64)> {
        let mut v: Vec<(u64, u64, u64)> = core
            .allocations
            .iter()
            .filter_map(|a| {
                a.sizing
                    .as_ref()
                    .filter(|s| s.capacity == 1 && !s.pin_in_device)
                    .map(|s| (s.unit_bytes, a.alignment as u64, s.maximum))
            })
            .collect();
        v.sort_unstable();
        v
    };
    let first_sig = spill_sig(&cores[0]);
    let symmetric_spill = cores.iter().skip(1).all(|c| spill_sig(c) == first_sig);

    if symmetric_spill && host_pt_budget.max_slope() <= 255 {
        if !all_ranks_fit(minimum_pages)? {
            return Ok(None);
        }
        let mut lo = minimum_pages;
        let mut hi = hi_bound;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if all_ranks_fit(mid)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return Ok(Some(lo));
    }
    // Asymmetric multi-rank spillable planes (or piecewise-linear high-slope row aliases):
    // pure Tarski greatest-fixed-point descent.
    // Because `F(d) = max_d_for_fixed_pt(peak_pt_bytes(d), d)` is monotone and never skips any
    // feasible candidate in `(F(d), d]`, this never discards a larger feasible split even when
    // peak host bytes shift between ranks or granule steps jump.
    let mut d = hi_bound;
    let max_steps = hi_bound.saturating_sub(minimum_pages);
    for _ in 0..=max_steps {
        let pt_bytes = peak_pt_bytes(d)?;
        let Some(next_d) = max_d_for_fixed_pt(pt_bytes, d)? else {
            return Ok(None);
        };
        if next_d >= d {
            return Ok(Some(d));
        }
        d = next_d;
    }
    if all_ranks_fit(d)? {
        Ok(Some(d))
    } else {
        Ok(None)
    }
}

/// Scalar geometry and budget inputs for [`converge_host_kv_plan`].
#[derive(Clone, Debug)]
pub(super) struct HostKvPlanRequest {
    pub(super) extend: KvCacheExtend,
    pub(super) initial_device_pages: u64,
    pub(super) initial_rows: u64,
    pub(super) active: u64,
    pub(super) width: u64,
    pub(super) page_tokens: u64,
    pub(super) page_width: u64,
    pub(super) virtual_pages: u64,
    pub(super) ceiling: Option<PageLimit>,
    /// Guarded target page floor for `KvCacheExtend::Auto` (ignored for `Ram` and `Tokens`).
    pub(super) auto_floor_pages: u64,
    pub(super) host_ram_available: u64,
    pub(super) local_ranks: usize,
    pub(super) host_pt_budget: HostPtBudget,
    pub(super) host_vmm_supported: bool,
}

/// Jointly solve `(device_pages, host_pages)` for two-tier CUDA VMM KV caching, respecting both
/// per-rank VRAM budgets (including `pin_in_device` KV planes across `[0, total_pages)` and GPU
/// page-table overhead for host mappings) and host RAM limits. Unaliased host-tier chunks of
/// the symmetric replicated KV planes named in `replicated_allocs` are charged `1x` physical
/// host RAM; sharded planes and snapshot-aliased host chunks are charged `local_ranks`x.
pub(super) fn converge_host_kv_plan(
    cores: &[Core],
    available: &[u64],
    replicated_allocs: &std::collections::HashSet<String>,
    req: HostKvPlanRequest,
    capture_reserve: impl Fn(usize, u64) -> Option<u64>,
) -> Result<HostKvPlan> {
    let HostKvPlanRequest {
        extend,
        initial_device_pages,
        initial_rows,
        active,
        width,
        page_tokens,
        page_width,
        virtual_pages,
        ceiling,
        auto_floor_pages,
        host_ram_available,
        local_ranks,
        host_pt_budget,
        host_vmm_supported,
    } = req;
    let unchanged = HostKvPlan {
        device_pages: initial_device_pages,
        host_pages: 0,
        total_rows: initial_rows,
        host_bytes_per_rank: 0,
        cluster_host_bytes: 0,
        device_page_table_bytes: 0,
        limiting: None,
    };
    if extend == KvCacheExtend::Off || cores.is_empty() {
        return Ok(unchanged);
    }
    let has_pinned = cores.iter().any(|c| {
        c.allocations
            .iter()
            .any(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 1 && s.pin_in_device))
    });
    let has_spillable = has_spillable_kv_plane(cores);
    let execution = execution_row_count(active, width)?;
    let minimum_pages = minimum_kv_pages(active, page_tokens, ceiling)?;
    let max_pages = ceiling.map_or(virtual_pages, |limit| limit.maximum.min(virtual_pages));
    let ranks = local_ranks.max(1) as u64;
    let share_replicated = ranks > 1 && !replicated_allocs.is_empty();
    let cluster_and_per_rank_host_bytes =
        |dev_pages: u64, total_pages: u64| -> Result<(u64, u64)> {
            cluster_and_per_rank_host_tier_bytes(
                cores,
                replicated_allocs,
                execution,
                dev_pages,
                total_pages,
                ranks,
            )
        };

    let solve_for_total =
        |total_pages: u64, cluster_host_budget: u64| -> Result<Option<(u64, u64, u64)>> {
            let Some(dev_pages) = max_device_pages_for_total(
                cores,
                available,
                DevicePageSolveParams {
                    execution,
                    minimum_pages,
                    total_pages,
                    max_device_cap: initial_device_pages,
                    host_pt_budget: &host_pt_budget,
                },
                &capture_reserve,
            )?
            else {
                return Ok(None);
            };
            let (cluster_bytes, host_bytes) =
                cluster_and_per_rank_host_bytes(dev_pages, total_pages)?;
            if cluster_bytes > cluster_host_budget {
                return Ok(None);
            }
            Ok(Some((dev_pages, host_bytes, cluster_bytes)))
        };

    let (target_total, resolved_device, host_bytes_per_rank, cluster_host_bytes, limiting) =
        match extend {
            KvCacheExtend::Off => unreachable!(),
            KvCacheExtend::Auto | KvCacheExtend::Ram => {
                if matches!(extend, KvCacheExtend::Ram) && !host_vmm_supported {
                    return Err(invalid(
                        "--kv-cache-extend ram requires discrete GPUs with host-backed CUDA VMM support",
                    ));
                }
                let mut high = if matches!(extend, KvCacheExtend::Auto) {
                    auto_floor_pages.min(max_pages)
                } else {
                    max_pages
                };
                if !host_vmm_supported || !has_spillable || initial_device_pages >= high {
                    return Ok(unchanged);
                }
                let mut low = initial_device_pages;
                let mut best: Option<(u64, u64, u64, u64)> = None;
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if let Some((dev_pages, host_bytes, cluster_bytes)) =
                        solve_for_total(mid, host_ram_available)?
                    {
                        low = mid;
                        best = Some((mid, dev_pages, host_bytes, cluster_bytes));
                    } else {
                        high = mid - 1;
                    }
                }
                let Some((total, dev_pages, host_bytes, cluster_bytes)) = best else {
                    return Ok(unchanged);
                };
                let lim = if ceiling.is_some_and(|c| total == c.maximum) {
                    None
                } else if total == virtual_pages {
                    Some("prepared extent")
                } else if has_pinned && total < max_pages && {
                    let next_total = total + 1;
                    max_device_pages_for_total(
                        cores,
                        available,
                        DevicePageSolveParams {
                            execution,
                            minimum_pages,
                            total_pages: next_total,
                            max_device_cap: initial_device_pages,
                            host_pt_budget: &host_pt_budget,
                        },
                        &capture_reserve,
                    )?
                    .is_none()
                        && {
                            let (_, next_host_bytes) =
                                cluster_and_per_rank_host_bytes(minimum_pages, next_total)?;
                            let pt_at_min = host_pt_budget.pt_bytes(next_host_bytes);
                            let mut fits_without_pinned = true;
                            for (rank_idx, core) in cores.iter().enumerate() {
                                let Some(cap) = capture_reserve(rank_idx, next_total) else {
                                    fits_without_pinned = false;
                                    break;
                                };
                                let base_need = row_backing_bytes(core, execution)?
                                    .checked_add(bytes(core, 1, minimum_pages)?)
                                    .and_then(|v| v.checked_add(pt_at_min))
                                    .and_then(|v| v.checked_add(cap));
                                if base_need.is_none_or(|need| need > available[rank_idx]) {
                                    fits_without_pinned = false;
                                    break;
                                }
                            }
                            fits_without_pinned
                        }
                } {
                    Some("pinned device KV VRAM")
                } else if matches!(extend, KvCacheExtend::Auto) {
                    Some("host RAM (auto)")
                } else {
                    Some("host RAM")
                };
                (total, dev_pages, host_bytes, cluster_bytes, lim)
            }
            KvCacheExtend::Tokens(target_tokens) => {
                let target_pages = target_tokens.get().div_ceil(page_width);
                if let Some(limit) = ceiling
                    && target_pages > limit.maximum
                {
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} ({target_pages} pages) exceeds --kv-cache-limit ({} pages, {} tokens); set --kv-cache-limit memory to extend beyond the KV limit",
                        limit.maximum,
                        limit.maximum.saturating_mul(page_width),
                    )));
                }
                if target_pages <= initial_device_pages {
                    return Ok(unchanged);
                }
                if target_pages > virtual_pages {
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} ({target_pages} pages) exceeds prepared KV virtual extent ({virtual_pages} pages, {} tokens)",
                        virtual_pages.saturating_mul(page_width),
                    )));
                }
                if !host_vmm_supported {
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} exceeds device KV capacity ({} tokens) and requires discrete GPUs with host-backed CUDA VMM support",
                        initial_device_pages.saturating_mul(page_width),
                    )));
                }
                if !has_spillable {
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} exceeds device KV capacity ({} tokens) and cannot spill to host VMM because all KV planes are pinned in device VRAM",
                        initial_device_pages.saturating_mul(page_width),
                    )));
                }
                let Some(dev_pages) = max_device_pages_for_total(
                    cores,
                    available,
                    DevicePageSolveParams {
                        execution,
                        minimum_pages,
                        total_pages: target_pages,
                        max_device_cap: initial_device_pages,
                        host_pt_budget: &host_pt_budget,
                    },
                    &capture_reserve,
                )?
                else {
                    let extra_pinned = cores
                        .iter()
                        .map(|c| pinned_device_extra_kv_bytes(c, minimum_pages, target_pages))
                        .try_fold(0u64, |a, b| Ok::<_, crate::Error>(a.max(b?)))?;
                    let (_, host_at_min) =
                        cluster_and_per_rank_host_bytes(minimum_pages, target_pages)?;
                    let pt_bytes = host_pt_budget.pt_bytes(host_at_min);
                    let extra_capture = (0..cores.len()).fold(0u64, |acc, r| {
                        let delta = match capture_reserve(r, target_pages) {
                            Some(at_target) => at_target
                                .saturating_sub(capture_reserve(r, minimum_pages).unwrap_or(0)),
                            None => u64::MAX,
                        };
                        acc.max(delta)
                    });
                    let total_extra = extra_pinned
                        .saturating_add(pt_bytes)
                        .saturating_add(if extra_capture == u64::MAX { 0 } else { extra_capture });
                    let capture_detail = if extra_capture == u64::MAX {
                        " + capture reserve overflow".to_string()
                    } else if extra_capture > 0 {
                        format!(" + {} MiB capture reserve", extra_capture.div_ceil(1 << 20))
                    } else {
                        String::new()
                    };
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} requires {} MiB of additional device VRAM ({} MiB pinned KV planes + {} MiB GPU page-table overhead{capture_detail}), leaving insufficient VRAM for minimum device KV",
                        total_extra.div_ceil(1 << 20),
                        extra_pinned.div_ceil(1 << 20),
                        pt_bytes.div_ceil(1 << 20),
                    )));
                };
                let (cluster_need, host_bytes) =
                    cluster_and_per_rank_host_bytes(dev_pages, target_pages)?;
                if cluster_need > host_ram_available {
                    if share_replicated {
                        return Err(invalid(format!(
                            "--kv-cache-extend {target_tokens} requires {:.2} GiB host RAM total ({:.2} GiB per rank) for {} host KV pages, but only {:.2} GiB are available",
                            cluster_need as f64 / (1u64 << 30) as f64,
                            host_bytes as f64 / (1u64 << 30) as f64,
                            target_pages - dev_pages,
                            host_ram_available as f64 / (1u64 << 30) as f64,
                        )));
                    }
                    let per_rank = host_ram_available / ranks;
                    return Err(invalid(format!(
                        "--kv-cache-extend {target_tokens} requires {:.2} GiB host RAM per rank for {} host KV pages, but only {:.2} GiB per rank are available",
                        host_bytes as f64 / (1u64 << 30) as f64,
                        target_pages - dev_pages,
                        per_rank as f64 / (1u64 << 30) as f64,
                    )));
                }
                (
                    target_pages,
                    dev_pages,
                    host_bytes,
                    cluster_need,
                    Some("kv-cache-extend"),
                )
            }
        };

    if target_total <= resolved_device {
        return Ok(unchanged);
    }
    let total_cached = snapshot_rows_for_pages(cores, execution, target_total)?;
    Ok(HostKvPlan {
        device_pages: resolved_device,
        host_pages: target_total - resolved_device,
        total_rows: (execution + total_cached).max(initial_rows),
        host_bytes_per_rank,
        cluster_host_bytes,
        device_page_table_bytes: host_pt_budget.pt_bytes(host_bytes_per_rank),
        limiting,
    })
}

pub(super) fn minimum_kv_pages(
    active: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
) -> Result<u64> {
    if page_tokens == 0 {
        return Err(invalid("model requires a positive cache page size"));
    }
    let pages = match page_limit {
        Some(limit) => limit.minimum,
        None => active
            .checked_mul(8192u64.div_ceil(page_tokens))
            .ok_or_else(|| invalid("minimum KV storage overflows page capacity"))?,
    };
    if pages == 0 {
        return Err(invalid("KV cache limit leaves no physical pages"));
    }
    Ok(pages)
}

pub(super) fn draft_page_offset(contract: &crate::model::PreparedContract) -> u64 {
    contract
        .cache
        .page_tables
        .iter()
        .filter(|view| {
            contract
                .graphs
                .iter()
                .any(|g| g.inputs.iter().any(|b| b.buffer == view.buffer))
        })
        .map(|view| view.page_offset as u64)
        .max()
        .unwrap_or(0)
}

pub(super) fn page_ceiling(
    mode: KvCacheLimit,
    integrated: bool,
    context: u64,
    active: u64,
    contract: &crate::model::PreparedContract,
) -> Result<Option<PageLimit>> {
    let draft = draft_page_offset(contract);
    page_ceiling_for_draft(
        mode,
        integrated,
        context,
        active,
        contract.cache.page_tokens as u64,
        draft,
    )
}

pub(super) fn aligned_plane_bytes(
    units: u64,
    unit_bytes: u64,
    alignment: u64,
    maximum: u64,
) -> Result<u64> {
    if units > maximum {
        return Err(invalid("cache capacity exceeds its virtual extent"));
    }
    let align = alignment.max(1);
    units
        .checked_mul(unit_bytes)
        .and_then(|n| n.checked_add(align - 1))
        .ok_or_else(|| invalid("cache allocation size overflow"))
        .map(|n| n / align * align)
}

pub(super) fn kv_planes_backing_bytes(planes: &[KvPlaneBounds], pages: u64) -> Result<u64> {
    planes.iter().try_fold(0u64, |total, plane| {
        let size = aligned_plane_bytes(pages, plane.unit_bytes, plane.alignment, plane.maximum)?;
        total
            .checked_add(size)
            .ok_or_else(|| invalid("cache allocation size overflow"))
    })
}

pub(super) fn state_row_backing_bytes(
    units: u64,
    unit_bytes: u64,
    alignment: u64,
    maximum: u64,
) -> Result<u64> {
    let span = aligned_plane_bytes(units, unit_bytes, alignment, maximum)?;
    if units == 0 {
        return Ok(span);
    }
    let saved = super::cache_memory::sentinel_saved_bytes(unit_bytes, alignment.max(1));
    Ok(span - saved)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MinCacheRequirement {
    pub(super) execution_rows: u64,
    pub(super) minimum_pages: u64,
    pub(super) state_bytes: u64,
    pub(super) kv_bytes: u64,
}

impl MinCacheRequirement {
    pub(super) fn total_bytes(self) -> Result<u64> {
        self.state_bytes
            .checked_add(self.kv_bytes)
            .ok_or_else(|| invalid("minimum cache footprint overflow"))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn min_cache_requirement(
    mode: KvCacheLimit,
    integrated: bool,
    context: u64,
    active: u64,
    rows_per_request: u64,
    physical_page_tokens: u64,
    logical_page_tokens: u64,
    draft_page_offset: u64,
    state_row_unit_bytes: u64,
    state_row_alignment: u64,
    state_row_maximum: u64,
    kv_planes: &[KvPlaneBounds],
    preferred_tokens: Option<u64>,
) -> Result<MinCacheRequirement> {
    let execution_rows = execution_row_count(active, rows_per_request)?;
    if kv_planes.is_empty() && physical_page_tokens == 0 && logical_page_tokens == 0 {
        let state_bytes = if state_row_unit_bytes > 0 {
            state_row_backing_bytes(
                execution_rows,
                state_row_unit_bytes,
                state_row_alignment,
                state_row_maximum,
            )?
        } else {
            0
        };
        return Ok(MinCacheRequirement {
            execution_rows,
            minimum_pages: 0,
            state_bytes,
            kv_bytes: 0,
        });
    }
    let ceiling = page_ceiling_for_draft(
        mode,
        integrated,
        context,
        active,
        logical_page_tokens,
        draft_page_offset,
    )?;
    let mut minimum_pages = minimum_kv_pages(active, physical_page_tokens, ceiling)?;
    let maximum_pages = kv_planes.iter().map(|plane| plane.maximum)
        .fold(ceiling.map_or(u64::MAX, |limit| limit.maximum), u64::min);
    if let Some(tokens) = preferred_tokens {
        let width = NonZeroU64::new(logical_page_tokens)
            .ok_or_else(|| invalid("model requires a positive logical KV page size"))?;
        let pages = tokens.div_ceil(width.get()).min(maximum_pages);
        minimum_pages = minimum_pages.max(pages);
    }
    let state_bytes = if state_row_unit_bytes > 0 {
        state_row_backing_bytes(
            execution_rows,
            state_row_unit_bytes,
            state_row_alignment,
            state_row_maximum,
        )?
    } else {
        0
    };
    let kv_bytes = if !kv_planes.is_empty() {
        if maximum_pages < minimum_pages {
            return Err(invalid(
                "prepared virtual extent cannot hold minimum KV capacity",
            ));
        }
        kv_planes_backing_bytes(kv_planes, minimum_pages)?
    } else {
        0
    };
    Ok(MinCacheRequirement {
        execution_rows,
        minimum_pages,
        state_bytes,
        kv_bytes,
    })
}

/// Host memory breakdown planned for a deployment's Engram embedding tables on one host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EngramHostPlan {
    pub(super) storage: crate::engram::Storage,
    pub(super) resident_scales: bool,
    pub(super) resident_bytes: u64,
    pub(super) staging_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) prefetch_enabled: bool,
    pub(super) prefetch_queue_bytes: u64,
    pub(super) defer_row_cache: bool,
    pub(super) total_bytes: u64,
}

/// Host memory planned for Engram embedding tables at cache-sizing time, split
/// between bytes already resident before `Plan cache` and bytes deferred until
/// after GPU cache and async-transfer allocations complete.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EmbeddingHostMemory {
    pub(super) loaded: u64,
    pub(super) deferred: u64,
}

impl EmbeddingHostMemory {
    pub(super) fn total(self) -> u64 {
        self.loaded.saturating_add(self.deferred)
    }
}

/// Resolve the integrated-GPU `loaded` footprint and `future` reservation when
/// `embedding` may defer part of its host allocation until after cache sizing.
pub(super) fn integrated_cache_accounting(
    cores_fixed: u64,
    observed_drop: u64,
    other_future: u64,
    embedding: EmbeddingHostMemory,
) -> Result<(u64, u64)> {
    let fixed = cores_fixed
        .checked_add(embedding.loaded)
        .ok_or_else(|| invalid("resident host memory overflows the shared budget"))?;
    let loaded = fixed.max(observed_drop);
    let future = other_future
        .checked_add(embedding.deferred)
        .ok_or_else(|| invalid("deferred host memory overflows the shared budget"))?;
    Ok((loaded, future))
}

impl EngramHostPlan {
    pub(super) fn host_memory(&self, defer_row_cache: bool) -> EmbeddingHostMemory {
        if defer_row_cache {
            EmbeddingHostMemory {
                loaded: self.resident_bytes,
                deferred: self.total_bytes.saturating_sub(self.resident_bytes),
            }
        } else {
            EmbeddingHostMemory {
                loaded: self.total_bytes,
                deferred: 0,
            }
        }
    }
}

/// Convert a policy-resolved [`super::policy::ResolvedEmbeddingPlan`] into a concrete
/// [`EngramHostPlan`], preserving single-source-of-truth storage, cache, prefetch, and row-cache
/// deferral semantics.
pub(super) fn engram_host_plan_from_resolved(
    has_tables: bool,
    resolved: super::policy::ResolvedEmbeddingPlan,
    weight_bytes: u64,
    scale_bytes: u64,
    staging_bytes: u64,
    prefetch_queue_bytes: u64,
) -> Result<EngramHostPlan> {
    if !has_tables {
        return Ok(EngramHostPlan::default());
    }
    let storage = resolved.storage;
    let resident_scales = resolved.resident_scales;
    let mut cache_bytes = resolved.cache_bytes;
    let ram = storage == crate::engram::Storage::Ram;
    let promo_total = if resident_scales {
        weight_bytes
    } else {
        weight_bytes
            .checked_add(scale_bytes)
            .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?
    };
    let all_tables_fit =
        storage == crate::engram::Storage::Disk && promo_total > 0 && cache_bytes >= promo_total;
    let resident_bytes = if ram || all_tables_fit {
        weight_bytes
            .checked_add(scale_bytes)
            .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?
    } else if resident_scales {
        scale_bytes
    } else {
        0
    };
    if all_tables_fit {
        cache_bytes = 0;
    }
    let prefetch_enabled = resolved.prefetch_enabled && cache_bytes != 0;
    let defer_row_cache = resolved.defer_row_cache && cache_bytes != 0;
    let prefetch_queue_bytes = if prefetch_enabled {
        prefetch_queue_bytes
    } else {
        0
    };
    let total_bytes = resident_bytes
        .checked_add(staging_bytes)
        .and_then(|bytes| bytes.checked_add(cache_bytes))
        .and_then(|bytes| bytes.checked_add(prefetch_queue_bytes))
        .ok_or_else(|| {
            invalid("embedding tables, staging, and row cache exceed the memory budget")
        })?;
    Ok(EngramHostPlan {
        storage,
        resident_scales,
        resident_bytes,
        staging_bytes,
        cache_bytes,
        prefetch_enabled,
        prefetch_queue_bytes,
        defer_row_cache,
        total_bytes,
    })
}

/// Compute Engram host memory through [`super::policy::resolve_auto_embedding_plan`] for both
/// automatic tiering and explicit storage overrides.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_engram_host_memory_with_budget(
    has_tables: bool,
    has_scale_planes: bool,
    weight_bytes: u64,
    scale_bytes: u64,
    smallest_table_weight_bytes: u64,
    staging_bytes: u64,
    prefetch_queue_bytes: u64,
    integrated: bool,
    auto_ram_budget: Option<u64>,
    options: &LoadOptions,
) -> Result<EngramHostPlan> {
    if !has_tables {
        return Ok(EngramHostPlan::default());
    }
    let explicit_storage = options
        .embedding_table_storage
        .or_else(|| auto_ram_budget.is_none().then_some(crate::engram::Storage::default()));
    let resolved = super::policy::resolve_auto_embedding_plan(
        super::policy::EmbeddingProfile {
            has_tables,
            has_scale_planes,
            has_prefetch_mailboxes: prefetch_queue_bytes > 0,
            weight_bytes,
            scale_bytes,
            smallest_table_weight_bytes,
            staging_and_queue_bytes: staging_bytes.saturating_add(prefetch_queue_bytes),
        },
        auto_ram_budget.unwrap_or(0),
        integrated,
        explicit_storage,
        options.embedding_table_cache_bytes,
        options.embedding_table_resident_scales,
        options.no_embedding_table_prefetch,
    );
    engram_host_plan_from_resolved(
        has_tables,
        resolved,
        weight_bytes,
        scale_bytes,
        staging_bytes,
        prefetch_queue_bytes,
    )
}

/// Compute single-source-of-truth per-group embedding table storage plans and refine `plan` using
/// the concrete table catalog so RAM-promoted tables are counted in `resident_bytes` (loaded
/// before KV sizing) while only leftover disk row-cache bytes and their prefetch queues remain in
/// `cache_bytes` / `prefetch_queue_bytes`.
pub(super) fn refine_engram_plan(
    mut plan: EngramHostPlan,
    engram_groups: &[(crate::engram::Index, Vec<usize>)],
    engram_tokens: &[usize],
    integrated: bool,
    options: &LoadOptions,
) -> Result<(EngramHostPlan, crate::engram::GroupsStoragePlan)> {
    if engram_groups.is_empty() {
        return Ok((plan, crate::engram::GroupsStoragePlan::default()));
    }
    let storage = plan.storage;
    let loader_cache_budget = if storage == crate::engram::Storage::Ram {
        0
    } else if options.embedding_table_storage.is_none() {
        options.embedding_table_cache_bytes.unwrap_or(plan.cache_bytes)
    } else {
        options.embedding_cache_bytes(true, integrated)
    };
    let max_disk_row_cache_bytes = if storage == crate::engram::Storage::Disk
        && options.embedding_table_storage.is_none()
        && options.embedding_table_cache_bytes.is_none()
    {
        Some(if integrated {
            super::policy::DEFAULT_UNIFIED_EMBEDDING_CACHE_CAP
        } else {
            super::policy::DEFAULT_DISCRETE_EMBEDDING_CACHE_CAP
        })
    } else {
        None
    };
    let planned = crate::engram::plan_groups_storage(
        engram_groups,
        engram_tokens,
        storage,
        loader_cache_budget,
        plan.resident_scales,
        max_disk_row_cache_bytes,
    )?;
    let mut prefetch_queue_bytes = 0u64;
    if planned.cache_bytes != 0 && !options.no_embedding_table_prefetch {
        for ((index, ranks), table_plans) in engram_groups.iter().zip(&planned.group_plans) {
            prefetch_queue_bytes = prefetch_queue_bytes
                .checked_add(crate::engram::prefetch_queue_bytes_filtered(
                    index,
                    ranks.len(),
                    Some(table_plans),
                )?)
                .ok_or_else(|| invalid("Engram prefetch queue size overflow"))?;
        }
    }
    let prefetch_enabled =
        planned.cache_bytes != 0 && prefetch_queue_bytes != 0 && !options.no_embedding_table_prefetch;
    plan.resident_bytes = planned.resident_bytes;
    plan.cache_bytes = planned.cache_bytes;
    plan.prefetch_enabled = prefetch_enabled;
    plan.prefetch_queue_bytes = prefetch_queue_bytes;
    plan.defer_row_cache =
        integrated && plan.storage == crate::engram::Storage::Disk && planned.cache_bytes != 0;
    plan.total_bytes = plan
        .resident_bytes
        .checked_add(plan.staging_bytes)
        .and_then(|bytes| bytes.checked_add(plan.cache_bytes))
        .and_then(|bytes| bytes.checked_add(plan.prefetch_queue_bytes))
        .ok_or_else(|| {
            invalid("embedding tables, staging, and row cache exceed the memory budget")
        })?;
    Ok((plan, planned))
}

/// Pre-KV device and host memory reservations planned for prefix-cache offload, checkpoint
/// compression, and vision input windows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PrefixCachePlan {
    pub(super) codec_profile: Option<[u8; 32]>,
    pub(super) device_bytes: u64,
    pub(super) offload_host: u64,
    pub(super) tier_host: u64,
    pub(super) host_future: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_prefix_cache_overhead(
    cfg: &crate::offload::PrefixCacheOffload,
    geometry: &[CacheGeometry],
    rank_count: usize,
    active: usize,
    input_window: u64,
    source_window: u64,
    shard: Option<(usize, usize)>,
    integrated: bool,
    max_sequence_pages: Option<NonZeroU64>,
    minimum_pages: u64,
    initial_host_budget: impl FnOnce(u64) -> Result<u64>,
) -> Result<PrefixCachePlan> {
    cfg.validate_compression()
        .map_err(|error| invalid(error.to_string()))?;
    let capture = cfg.pool_only() && shard.is_none();
    let compression_requested = cfg.compression != crate::offload::KvCompression::Off;
    let codec_profile = if compression_requested {
        Some(flare_selene::codec_copy::checked_profile(geometry).map_err(invalid)?)
    } else {
        None
    };
    let has_pool = cfg.pool.is_some();
    let has_memory = cfg.memory_bytes.unwrap_or(0) != 0 || capture;
    let has_disk = cfg.disk.is_some() && cfg.disk_limit != Some(0);
    let compression_active = compression_requested && (has_pool || has_memory || has_disk);
    let codec_instances =
        (u64::from(has_pool) + u64::from(has_memory) + u64::from(has_disk)).max(1);
    let restore_host = if compression_active {
        let per_tier = geometry
            .iter()
            .try_fold(0u64, |total, g| {
                let [page, row] = flare_selene::shared::codec_layout::plans(g)
                    .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                let staging = page.original_bytes().max(row.original_bytes()) as u64;
                let encode = if cfg.compression == crate::offload::KvCompression::Cpu {
                    page.max_packet().max(row.max_packet()) as u64
                } else {
                    // GPU pinned staging holds up to one page batch (or one row) plus metadata.
                    let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                        .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
                    let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                        .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
                    let batch = flare_selene::shared::gpu_codec::GpuPlan::page_batch_cap(
                        &page_gpu, &row_gpu,
                    );
                    (page_gpu.max_packet() * batch).max(row_gpu.max_packet()) as u64 + (1 << 20)
                };
                let share = staging.saturating_add(encode);
                total
                    .checked_add(share)
                    .ok_or_else(|| invalid("codec restore host scratch overflows memory"))
            })?
            .saturating_mul(codec_instances);
        // Bounded async CPU host-compression wave scratch (pages) + one-rank row staging.
        let async_cpu_scratch =
            if has_memory && cfg.compression == crate::offload::KvCompression::Cpu {
                let mut page_max_all_ranks = 0u64;
                let mut row_staging_max = 0u64;
                let mut row_encoded_all_ranks = 0u64;
                for g in geometry {
                    let [page, row] = flare_selene::shared::codec_layout::plans(g)
                        .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                    page_max_all_ranks =
                        page_max_all_ranks.saturating_add(page.max_packet() as u64);
                    row_staging_max = row_staging_max
                        .max((row.original_bytes() as u64).saturating_add(row.max_packet() as u64));
                    row_encoded_all_ranks =
                        row_encoded_all_ranks.saturating_add(row.original_bytes() as u64);
                }
                let page_wave = (flare_selene::memory::CPU_COMPRESS_PAGE_SCRATCH_BYTES as u64)
                    .max(page_max_all_ranks);
                page_wave.max(row_staging_max.saturating_add(row_encoded_all_ranks))
            } else {
                0
            };
        per_tier.saturating_add(async_cpu_scratch)
    } else {
        0
    };
    let codec_device = if compression_active && cfg.compression == crate::offload::KvCompression::Gpu
    {
        let mut per_rank_device = 0u64;
        for g in geometry {
            let [page, row] = flare_selene::shared::codec_layout::plans(g)
                .map_err(|e| invalid(format!("invalid GPU codec layout: {e}")))?;
            let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
            let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
            let ws = flare_selene::shared::gpu_codec::GpuPlan::workspace_bytes_estimate_pair(
                &page_gpu, &row_gpu,
            );
            per_rank_device = per_rank_device.max(ws);
        }
        per_rank_device
    } else {
        0
    };
    let (device_bytes, offload_host, tier_host) = if cfg.enabled() {
        let layout = flare_selene::Layout::new(geometry)?;
        let staging = input_window;
        let initial_budget = initial_host_budget(if capture {
            0
        } else {
            cfg.memory_bytes.unwrap_or(0)
        })?;
        let (device, tier_host) = cfg.headroom_with_inputs_for_budget(
            rank_count,
            &layout,
            crate::offload::PrepareInputs {
                max_active: active,
                input_staging: staging,
                shard,
                integrated,
                max_sequence_pages,
            },
            capture.then_some(minimum_pages),
            initial_budget,
        )?;
        let device = device
            .checked_add(codec_device)
            .ok_or_else(|| invalid("GPU codec workspace overflows device memory"))?;
        let index = if staging == 0 {
            0
        } else {
            flare_selene::input::INDEX_HEADROOM_BYTES
        };
        let host = tier_host
            .checked_add(index)
            .and_then(|n| n.checked_add(restore_host))
            .ok_or_else(|| invalid("prepared input staging overflows host memory"))?;
        (device, host, tier_host)
    } else {
        (0, 0, 0)
    };
    let host_future = planned_host_future(offload_host, input_window, source_window)?;
    Ok(PrefixCachePlan {
        codec_profile,
        device_bytes,
        offload_host,
        tier_host,
        host_future,
    })
}

/// Size one `Capacity::DEVICE_POOL` allocation against remaining rank budget, returning
/// `Ok(chosen)` when `chosen >= min_pool` or `Err(chosen)` when the pool cannot meet its floor.
#[allow(clippy::too_many_arguments)]
pub(super) fn size_device_pool_step(
    remaining: u64,
    min_cache: u64,
    preferred_cache: u64,
    later_min_pools: u64,
    device_total: u64,
    min_pool: u64,
    max_pool: u64,
    alignment: u64,
    pool_vram_limit: Option<super::PoolMemoryLimit>,
) -> std::result::Result<u64, u64> {
    let reserved = min_cache.saturating_add(later_min_pools);
    let avail_for_pool = remaining.saturating_sub(reserved);
    let cap = pool_vram_limit.map(|limit| limit.cap_bytes(avail_for_pool, device_total));
    // A configured reserve is relative to the budget after mandatory costs. Applying it
    // to the preferred KV remainder would charge the same spare memory twice.
    let after_preference = remaining
        .saturating_sub(preferred_cache)
        .saturating_sub(later_min_pools);
    let budget = avail_for_pool.min(after_preference.max(min_pool));
    let chosen = crate::async_transfer::resolve_pool_bytes(budget, cap, max_pool, alignment);
    if chosen < min_pool {
        Err(chosen)
    } else {
        Ok(chosen)
    }
}

/// Minimum per-rank device VRAM needed to satisfy `--kv-cache-extend <TOKENS>` without letting
/// `Capacity::DEVICE_POOL` consume surplus VRAM above its mandatory floor.
///
/// Covers `STATE_ROWS` execution backing, pinned `KV_PAGES` across `[0, target_pages)`, spillable
/// `KV_PAGES` across `[0, minimum_pages)`, peak GPU page-table overhead for spilled pages, and any
/// graph-capture reserve at `target_pages`. Passed via `preferred_cache` (unclamped by the L0
/// `surplus / 2` cap) so `DEVICE_POOL` still satisfies `min_pool` cleanly and
/// `converge_host_kv_plan` retains canonical error handling when `min_pool + floor > available`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pinned_tokens_kv_floor(
    cores: &[Core],
    extend: KvCacheExtend,
    host_vmm_supported: bool,
    execution_rows: u64,
    minimum_pages: u64,
    page_width: u64,
    virtual_pages: u64,
    ceiling: Option<PageLimit>,
    host_pt_budget: &HostPtBudget,
    capture_reserve: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Vec<u64>> {
    let KvCacheExtend::Tokens(target_tokens) = extend else {
        return Ok(vec![0; cores.len()]);
    };
    let has_pinned = cores.iter().any(|core| {
        core.allocations.iter().any(|a| {
            a.sizing
                .as_ref()
                .is_some_and(|s| s.capacity == 1 && s.pin_in_device)
        })
    });
    let has_spillable = has_spillable_kv_plane(cores);
    if virtual_pages == 0 || !host_vmm_supported || (!has_spillable && !has_pinned) {
        return Ok(vec![0; cores.len()]);
    }
    let max_pages = ceiling.map_or(virtual_pages, |limit| limit.maximum.min(virtual_pages));
    let target_pages = target_tokens
        .get()
        .div_ceil(page_width.max(1))
        .max(minimum_pages)
        .min(max_pages);
    let peak_host = if has_spillable {
        cores
            .iter()
            .map(|c| host_tier_kv_bytes(c, minimum_pages, target_pages))
            .try_fold(0u64, |acc, b| Ok::<_, crate::Error>(acc.max(b?)))?
    } else {
        0
    };
    let pt_bytes = host_pt_budget.pt_bytes(peak_host);
    let mut floor = Vec::with_capacity(cores.len());
    for (rank_idx, core) in cores.iter().enumerate() {
        let cap = capture_reserve(rank_idx, target_pages).unwrap_or(0);
        let req = row_backing_bytes(core, execution_rows)?
            .checked_add(device_tier_kv_bytes(core, minimum_pages, target_pages)?)
            .and_then(|v| v.checked_add(pt_bytes))
            .and_then(|v| v.checked_add(cap))
            .ok_or_else(|| invalid("pinned KV cache target footprint overflow"))?;
        floor.push(req);
    }
    Ok(floor)
}

pub(super) struct AutomaticConcurrencyFitRequest<'a> {
    pub(super) execution_rows: u64,
    pub(super) pages: u64,
    pub(super) minimum_pages: u64,
    pub(super) extend: KvCacheExtend,
    pub(super) zero_kv: bool,
    pub(super) host_vmm_supported: bool,
    pub(super) page_width: u64,
    pub(super) virtual_pages: u64,
    pub(super) ceiling: Option<PageLimit>,
    pub(super) host_ram_available: u64,
    pub(super) local_ranks: usize,
    pub(super) host_pt_budget: &'a HostPtBudget,
}

/// Evaluate whether an automatic-concurrency candidate fits in local VRAM (and host RAM when
/// `--kv-cache-extend <TOKENS>` requires spilling beyond `pages`), accounting for `pin_in_device`
/// KV planes so `size_caches` steps down concurrency before mapping device pools rather than
/// hard-failing inside `converge_host_kv_plan`. `replicated_allocs` names the replicated KV
/// planes whose unaliased host-tier chunks are charged once across local ranks.
pub(super) fn automatic_concurrency_candidate_fits(
    cores: &[Core],
    available: &[u64],
    replicated_allocs: &std::collections::HashSet<String>,
    req: AutomaticConcurrencyFitRequest<'_>,
    capture_reserve: impl Fn(usize, u64) -> Option<u64>,
) -> Result<bool> {
    let extend_pages = if !req.zero_kv
        && req.host_vmm_supported
        && let KvCacheExtend::Tokens(target_tokens) = req.extend
    {
        let requested = target_tokens.get().div_ceil(req.page_width.max(1));
        let max_pages = req
            .ceiling
            .map_or(req.virtual_pages, |limit| limit.maximum.min(req.virtual_pages));
        (requested > req.pages && requested <= max_pages).then_some(requested)
    } else {
        None
    };
    let has_spillable = has_spillable_kv_plane(cores);
    let vram_pages = match extend_pages {
        Some(ext) if !has_spillable => req.pages.max(ext),
        _ => req.pages,
    };
    for (idx, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let required = row_backing_bytes(core, req.execution_rows)?
            .checked_add(bytes(core, 1, vram_pages)?)
            .and_then(|used| used.checked_add(capture_reserve(idx, vram_pages)?));
        if !required.is_some_and(|used| used <= budget) {
            return Ok(false);
        }
    }
    if let Some(ext_pages) = extend_pages
        && has_spillable
    {
        let Some(dev_pages) = max_device_pages_for_total(
            cores,
            available,
            DevicePageSolveParams {
                execution: req.execution_rows,
                minimum_pages: req.minimum_pages,
                total_pages: ext_pages,
                max_device_cap: ext_pages,
                host_pt_budget: req.host_pt_budget,
            },
            &capture_reserve,
        )?
        else {
            return Ok(false);
        };
        let ranks = (req.local_ranks as u64).max(1);
        let (cluster_host_bytes, _) = cluster_and_per_rank_host_tier_bytes(
            cores,
            replicated_allocs,
            req.execution_rows,
            dev_pages,
            ext_pages,
            ranks,
        )?;
        if cluster_host_bytes > req.host_ram_available {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Reserve the attainable portion of the shared KV target before growing device pools.
/// All mandatory pool minima have already been deducted from each rank's budget.
fn preferred_kv_reserve(
    cores: &[Core],
    budgets: &[u64],
    active: u64,
    width: u64,
    physical_page_tokens: u64,
    target: PageLimit,
    growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Vec<u64>> {
    let (_, pages, _) = capacities(
        cores,
        budgets,
        active,
        width,
        physical_page_tokens,
        Some(target),
        &growth,
    )?;
    let rows = execution_row_count(active, width)?;
    cores
        .iter()
        .enumerate()
        .map(|(rank, core)| {
            let kv = bytes(core, 1, pages)?;
            row_backing_bytes(core, rows)?
                .checked_add(kv)
                .and_then(|n| n.checked_add(growth(rank, pages)?))
                .ok_or_else(|| invalid("preferred KV footprint exceeds available cache backing"))
        })
        .collect()
}

pub(super) fn bytes(core: &Core, capacity: i32, units: u64) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == capacity)
                .map(|s| (a, s))
        })
        .try_fold(0u64, |total, (a, s)| {
            let size = aligned_plane_bytes(units, s.unit_bytes, a.alignment as u64, s.maximum)?;
            total
                .checked_add(size)
                .ok_or_else(|| invalid("cache allocation size overflow"))
        })
}

/// Physical bytes needed to back `units` continuation rows after aliasing null row zero's full
/// granules onto a single shared granule.
fn row_backing_bytes(core: &Core, units: u64) -> Result<u64> {
    let span = bytes(core, 0, units)?;
    if units == 0 {
        return Ok(span);
    }
    let saved: u64 = core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 0)
                .map(|s| (a, s))
        })
        .map(|(a, s)| super::cache_memory::sentinel_saved_bytes(s.unit_bytes, a.alignment as u64))
        .sum();
    Ok(span - saved)
}

/// Host memory reserved for post-KV-sizing allocations: offload tiers/index/restore staging plus
/// one prepared-input staging window and one decoded-source retention window.
fn planned_host_future(offload_host: u64, input_window: u64, source_window: u64) -> Result<u64> {
    offload_host
        .checked_add(input_window)
        .and_then(|bytes| bytes.checked_add(source_window))
        .ok_or_else(|| invalid("CPU image input windows overflow host memory"))
}

#[cfg(feature = "images")]
fn source_window_bytes(
    contract: &crate::model::PreparedContract,
    input_window: u64,
    context: u64,
) -> Result<u64> {
    if input_window == 0 {
        Ok(0)
    } else if contract.vision.enabled() {
        let context_tokens = usize::try_from(context)
            .map_err(|_| invalid("prepared context ceiling exceeds usize"))?;
        crate::frontend::images::ImageLimits::for_vision(&contract.vision, context_tokens)?
            .source_retention_bytes()
    } else {
        crate::frontend::images::ImageLimits::default().source_retention_bytes()
    }
}

#[cfg(not(feature = "images"))]
fn source_window_bytes(
    _contract: &crate::model::PreparedContract,
    _input_window: u64,
    _context: u64,
) -> Result<u64> {
    Ok(0)
}

/// Effective chain page count for pool-only host capture sizing.
fn capture_chain_pages(pages: u64, max_sequence_pages: NonZeroU64) -> u64 {
    pages.min(max_sequence_pages.get())
}

/// Host bytes the capture buffer grows beyond its `reserved` bytes to record a `pages`-page chain.
fn capture_host_growth(layout: &flare_selene::Layout, pages: u64, reserved: u64) -> Option<u64> {
    let slots = pages.checked_add(layout.row_slots() as u64)?;
    Some(slots.checked_mul(layout.page_record_bytes)?.saturating_sub(reserved))
}

/// Additional per-GPU cost above the capture buffer reserved before pool registration.
fn capture_growth(
    layout: &flare_selene::Layout,
    pages: u64,
    reserved: u64,
    host_free: u64,
    shared_ranks: u64,
) -> Option<u64> {
    let extra = capture_host_growth(layout, pages, reserved)?;
    let host_share = if shared_ranks == 0 { 0 } else { extra.div_ceil(shared_ranks) };
    if extra > host_free {
        return None;
    }
    host_share.checked_add(extra.div_ceil(512))
}

pub(super) fn capacities(
    cores: &[Core],
    available: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
    capture_growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<(u64, u64, u64)> {
    let has_kv_planes = cores.iter().any(|core| {
        core.allocations
            .iter()
            .any(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 1))
    });
    if !has_kv_planes && page_tokens == 0 {
        if cores.len() != available.len()
            || cores.is_empty()
            || !(1..=64).contains(&active)
            || width == 0
        {
            return Err(invalid("invalid cache planning geometry"));
        }
        let execution = execution_row_count(active, width)?;
        for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
            let rows: Vec<_> = core
                .allocations
                .iter()
                .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 0))
                .collect();
            if rows.len() != 1 {
                return Err(invalid("model requires a continuation-row allocation"));
            }
            if rows[0].maximum < execution {
                return Err(invalid(
                    "continuation virtual extent cannot hold execution state",
                ));
            }
            let fixed = row_backing_bytes(core, execution)?;
            if fixed > budget {
                return Err(invalid(format!(
                    "selected concurrency exceeds available memory: \
                     rank {rank} needs {fixed} bytes for {execution} state rows, \
                     but only {budget} bytes are available"
                )));
            }
        }
        return Ok((execution, 0, 0));
    }
    if cores.len() != available.len()
        || cores.is_empty()
        || !(1..=64).contains(&active)
        || width == 0
        || page_tokens == 0
    {
        return Err(invalid("invalid cache planning geometry"));
    }
    let execution = execution_row_count(active, width)?;
    let minimum_pages = minimum_kv_pages(active, page_tokens, page_limit)?;
    let mut cached = u32::MAX as u64 - execution;
    let mut maximum_pages = page_limit.map_or(u64::MAX, |limit| limit.maximum);
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let rows: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 0))
            .collect();
        let pages: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .collect();
        if rows.len() != 1 || pages.is_empty() {
            return Err(invalid(
                "model requires continuation-row and KV-page allocations",
            ));
        }
        let fixed = row_backing_bytes(core, execution)?;
        if fixed > budget {
            return Err(invalid(format!(
                "selected concurrency and verification width exceed available memory: \
                 rank {rank} needs {fixed} bytes for {execution} continuation rows, \
                 but only {budget} bytes are available"
            )));
        }
        cached = cached.min((budget - fixed) / rows[0].unit_bytes);
        if rows[0].maximum < execution {
            return Err(invalid(
                "continuation virtual extent cannot hold execution state and prefix cache",
            ));
        }
        cached = cached.min(rows[0].maximum - execution);
        maximum_pages = maximum_pages.min(pages.iter().map(|s| s.maximum).min().unwrap());
    }
    if maximum_pages < minimum_pages {
        return Err(invalid(
            "prepared virtual extent cannot hold minimum KV capacity",
        ));
    }
    let fits = |rows, pages| {
        cores.iter().zip(available).enumerate().all(|(rank, (p, &budget))| {
            row_backing_bytes(p, rows)
                .and_then(|n| {
                    n.checked_add(bytes(p, 1, pages)?)
                        .ok_or_else(|| invalid("cache footprint overflow"))
                })
                .is_ok_and(|device| {
                    capture_growth(rank, pages)
                        .and_then(|extra| device.checked_add(extra))
                        .is_some_and(|total| total <= budget)
                })
        })
    };
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let required = row_backing_bytes(core, execution)?
            .checked_add(bytes(core, 1, minimum_pages)?)
            .ok_or_else(|| invalid("cache footprint overflow"))?;
        if required > budget {
            return Err(invalid(format!(
                "available memory cannot hold execution state and minimum KV capacity: \
                 rank {rank} needs {required} bytes for {execution} continuation rows and \
                 {minimum_pages} KV pages, but only {budget} bytes are available"
            )));
        }
    }
    let (mut low, mut high) = (minimum_pages, maximum_pages);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(execution, mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    // Snapshot virtual rows alias KV backing; they do not consume another physical budget.
    cached = cached.min(snapshot_rows_for_pages(cores, execution, low)?);
    Ok((execution + cached, low, cached))
}

impl NativeModel {
    /// Refuse an occupied limit smaller than the known fixed model storage before loading it.
    pub(super) unsafe fn check_memory_limit(
        &self,
        cores: &[Core],
        prepared: &crate::model::PreparedContract,
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_host_bytes: u64,
    ) -> Result<()> {
        if !matches!(
            options.memory_limit,
            Some(MemoryLimit::Bytes(_) | MemoryLimit::Fraction(_))
        ) {
            return Ok(());
        }
        for ((rank, core), &memory) in self.ranks.iter().zip(cores).zip(initial) {
            let fixed = if rank.integrated {
                cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |total, (p, _)| {
                        fixed_bytes(p, true)
                            .and_then(|n| {
                                n.checked_add(min_device_pool_bytes(p)?)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                            .and_then(|n| {
                                total
                                    .checked_add(n)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                    })?
            } else {
                fixed_bytes(core, false)?
                    .checked_add(min_device_pool_bytes(core)?)
                    .ok_or_else(|| invalid("fixed memory and device pool minimum overflow"))?
            };
            let current = unsafe { rank.memory_snapshot()? };
            let loaded = fixed
                .checked_add(if rank.integrated {
                    embedding_host_bytes
                } else {
                    0
                })
                .and_then(|fixed| fixed.checked_add(memory.free.saturating_sub(current.free)))
                .ok_or_else(|| invalid("fixed memory and context footprint overflow"))?;
            limited_budget(
                current,
                loaded,
                options.memory_limit,
                headroom(&self.server_config, Some(prepared))?,
                rank.integrated,
                0,
            )?;
        }
        Ok(())
    }

    pub(super) unsafe fn size_caches(
        &mut self,
        cores: &mut [Core],
        prepared: &crate::model::PreparedContract,
        progress: &StartupProgress,
        active: usize,
        mode: CacheSizingMode,
        agree: &mut dyn super::model::CacheAgreement,
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_memory: EmbeddingHostMemory,
    ) -> Result<CacheSizing> {
        let probe = matches!(mode, CacheSizingMode::Probe { .. });
        let automatic = options.max_concurrency.is_none() && active > 1;
        // Peers check local minima before any host enters a collective that maps resources.
        let can_decline_locally = probe || (automatic && self.cluster().is_none());
        // Local host tiers register after cache backing; pool regions register before sizing.
        let reserve = headroom(&self.server_config, Some(prepared))?;
        let mut contract = prepared.clone();
        // The core also declares graphs excluded by runtime reductions. Their storage
        // requirements must not enlarge the selected cache budget.
        contract.graphs.retain(|g| {
            cores[0]
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .any(|graph| graph.name == g.graph)
        });
        let has_kv_planes = cores.iter().any(|core| {
            core.allocations
                .iter()
                .any(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 1))
        });
        let raw_page_tokens = self.server_config["page_tokens"].as_u64().unwrap_or(0);
        let zero_kv = !has_kv_planes && raw_page_tokens == 0 && contract.cache.page_tokens == 0;
        if zero_kv {
            if options.prefix_cache.enabled()
                || options.prefix_cache.compression != crate::offload::KvCompression::Off
            {
                return Err(invalid(
                    "prefix cache offload is not supported for models without a KV cache",
                ));
            }
            if options.kv_cache_limit != KvCacheLimit::Auto {
                return Err(invalid(
                    "KV cache limits are not supported for models without a KV cache",
                ));
            }
        }
        let page_tokens = if zero_kv {
            0
        } else {
            NonZeroU64::new(raw_page_tokens)
                .ok_or_else(|| invalid("model requires physical page geometry"))?
                .get()
        };
        let width = cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|graph| {
                contract
                    .graph(&graph.name)
                    .map(|g| g.state_rows_per_request as u64)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(1);
        let mut observations = self
            .ranks
            .iter()
            .map(|rank| unsafe { rank.memory_snapshot() })
            .collect::<Result<Vec<_>>>()?;
        if let CacheSizingMode::Probe {
            additional_device_bytes,
        } = mode
        {
            for memory in &mut observations {
                memory.free = memory.free.saturating_sub(additional_device_bytes);
            }
        }
        let integrated = self.ranks.iter().filter(|rank| rank.integrated).count() as u64;
        let integrated_state = (integrated > 0)
            .then(|| -> Result<(MemorySnapshot, u64, u64)> {
                let free = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free)
                    .min()
                    .unwrap();
                let total = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.total)
                    .min()
                    .unwrap();
                let cores_fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?;
                let observed_drop = initial
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free.saturating_sub(free))
                    .max()
                    .unwrap_or(0);
                let (loaded, deferred) =
                    integrated_cache_accounting(cores_fixed, observed_drop, 0, embedding_memory)?;
                Ok((MemorySnapshot { free, total }, loaded, deferred))
            })
            .transpose()?;
        let host_budget_for = |future: u64| -> Result<u64> {
            match integrated_state {
                Some((memory, loaded, deferred)) => Ok(integrated_offload_host_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    future.saturating_add(deferred),
                )),
                None => Ok(flare_selene::offload::host_pool_budget(future)?),
            }
        };
        let input_window = crate::offload::input_staging_bytes(&contract, |name| {
            cores[0]
                .execution
                .as_ref()?
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes)
        })?;
        let context_limit = self.server_config["max_sequence_tokens"]
            .as_u64()
            .and_then(NonZeroU64::new)
            .ok_or_else(|| invalid("model requires a prepared context ceiling"))?;
        let context = context_limit.get();
        let mut device_pool_names: Vec<String> = cores[0]
            .allocations
            .iter()
            .filter(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 2))
            .map(|a| a.name.clone())
            .collect();
        device_pool_names.sort();
        let (
            ceiling,
            max_sequence_pages,
            minimum_pages,
            extent,
            page_width,
            preferred_tokens,
            target_pages,
        ) = if zero_kv {
            (None, None, 0u64, 0u64, 0u64, None, 0u64)
        } else {
                let ceiling = match page_ceiling(
                    options.kv_cache_limit,
                    integrated > 0,
                    context,
                    active as u64,
                    &contract,
                ) {
                    Ok(ceiling) => ceiling,
                    Err(_)
                        if can_decline_locally
                            && matches!(options.kv_cache_limit, KvCacheLimit::Tokens(_))
                            && page_ceiling(
                                options.kv_cache_limit,
                                integrated > 0,
                                context,
                                1,
                                &contract,
                            )
                            .is_ok() =>
                    {
                        return Ok(CacheSizing::CandidateFits(false));
                    }
                    Err(err) => return Err(err),
                };
                let max_sequence_pages =
                    max_sequence_pages(context_limit, contract.cache.page_tokens)?;
                let minimum_pages = minimum_kv_pages(active as u64, page_tokens, ceiling)?;
                let extent = cores
                    .iter()
                    .flat_map(|core| &core.allocations)
                    .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
                    .map(|s| s.maximum)
                    .min()
                    .ok_or_else(|| invalid("missing KV page allocation"))?;
                let page_width = NonZeroU64::new(contract.cache.page_tokens as u64)
                    .ok_or_else(|| invalid("model requires a positive logical KV page size"))?
                    .get();
                let preferred_tokens = preferred_kv_tokens(options, !device_pool_names.is_empty());
                let target_pages = preferred_tokens
                    .map_or(minimum_pages, |tokens| tokens.div_ceil(page_width))
                    .min(ceiling.map_or(u64::MAX, |limit| limit.maximum))
                    .min(extent);
                (
                    ceiling,
                    Some(max_sequence_pages),
                    minimum_pages,
                    extent,
                    page_width,
                    preferred_tokens,
                    target_pages,
                )
            };
        let execution_rows = execution_row_count(active as u64, width)?;
        if can_decline_locally
            && (minimum_pages > extent
                || cores.iter().any(|core| {
                    core.allocations
                        .iter()
                        .filter_map(|a| a.sizing.as_ref())
                        .any(|s| s.capacity == 0 && s.maximum < execution_rows)
                }))
        {
            return Ok(CacheSizing::CandidateFits(false));
        }
        let capture = options.prefix_cache.pool_only() && self.cluster().is_none();
        let cfg = &options.prefix_cache;
        let compression_requested = cfg.compression != crate::offload::KvCompression::Off;
        let codec_layout = if compression_requested {
            let layout = contract.cache.codec_layout.as_ref().ok_or_else(|| {
                invalid("checkpoint compression requested, but the core was exported without a codec layout")
            })?;
            Some(layout)
        } else {
            None
        };
        let mut geometry = if cfg.enabled() {
            let execution_rows = execution_row_count(active as u64, width)?;
            cores
                .iter()
                .map(|core| {
                    cache_geometry(
                        core,
                        contract.cache.page_tokens as u64,
                        execution_rows,
                        1,
                        codec_layout,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        for g in &mut geometry {
            g.placement = cfg.compression;
        }
        let source_window = source_window_bytes(&contract, input_window, context)?;
        let prefix_plan = match plan_prefix_cache_overhead(
            cfg,
            &geometry,
            self.ranks.len(),
            active,
            input_window,
            source_window,
            self.cluster().map(|cluster| (cluster.rank, cluster.world)),
            integrated > 0,
            max_sequence_pages,
            minimum_pages,
            &host_budget_for,
        ) {
            Ok(plan) => plan,
            Err(crate::Error::Execution(crate::ExecutionError::Capacity(_))) if can_decline_locally => {
                return Ok(CacheSizing::CandidateFits(false));
            }
            Err(error) => return Err(error),
        };
        let codec_profile = prefix_plan.codec_profile;
        let offload_bytes = prefix_plan.device_bytes;
        let tier_host = prefix_plan.tier_host;
        let host_future = prefix_plan.host_future;
        let mut available = Vec::new();
        let mut loaded_bytes = Vec::new();
        for (index, (rank, core)) in self.ranks.iter().zip(cores.iter()).enumerate() {
            let (memory, loaded, future, share) = if rank.integrated {
                let memory = MemorySnapshot {
                    free: observations
                        .iter()
                        .zip(&self.ranks)
                        .filter(|(_, r)| r.integrated)
                        .map(|(m, _)| m.free)
                        .min()
                        .unwrap(),
                    total: observations[index].total,
                };
                let cores_fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?;
                let observed_drop = initial[index].free.saturating_sub(memory.free);
                let other_future = offload_bytes
                    .saturating_mul(integrated)
                    .saturating_add(host_future);
                let (loaded, future) = integrated_cache_accounting(
                    cores_fixed,
                    observed_drop,
                    other_future,
                    embedding_memory,
                )?;
                (memory, loaded, future, integrated)
            } else {
                (
                    observations[index],
                    fixed_bytes(core, false)?
                        .max(initial[index].free.saturating_sub(observations[index].free)),
                    offload_bytes,
                    1,
                )
            };
            if can_decline_locally
                && options
                    .memory_limit
                    .and_then(|limit| limit.occupied_bytes(memory.total))
                    .is_some_and(|limit| loaded.saturating_add(future) > limit)
            {
                return Ok(CacheSizing::CandidateFits(false));
            }
            available.push(
                limited_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    reserve,
                    rank.integrated,
                    future,
                )? / share,
            );
            loaded_bytes.push(loaded / share);
        }
        let peers = if let Some(cluster) = self.cluster().filter(|_| !probe) {
            agree.pool(crate::offload::shard::PoolOffer {
                enabled: options.prefix_cache.pool.is_some(),
                identity: if options.prefix_cache.pool.is_some() {
                    super::model::offload_identity(&self.server_config)?
                } else {
                    [0; 32]
                },
                layout: if options.prefix_cache.pool.is_none() {
                    [0; 16]
                } else {
                    flare_selene::geometry::fingerprint(&geometry)
                },
                codec_profile,
                rank: cluster.rank,
                world: cluster.world,
                gpu_uuid: if options.prefix_cache.pool.is_some() {
                    crate::cuda::device_uuid(self.ranks[0].device)?
                } else {
                    [0; 16]
                },
            })?
        } else {
            None
        };
        let mut pool_host_charge = 0u64;
        if let Some(pool) = options.prefix_cache.pool.as_ref().filter(|_| !probe) {
            let serving_pages = if automatic && self.cluster().is_none() {
                target_pages.max(minimum_pages)
            } else {
                minimum_pages
            };
            let minimum = cores
                .iter()
                .map(|core| {
                    row_backing_bytes(core, 1 + active as u64 * width)?
                        .checked_add(bytes(core, 1, serving_pages)?)
                        .and_then(|n| n.checked_add(min_device_pool_bytes(core).ok()?))
                        .ok_or_else(|| invalid("minimum cache footprint overflow"))
                })
                .collect::<Result<Vec<_>>>()?;
            // A local memory change between probe and allocation may invalidate this slot count.
            if can_decline_locally && minimum.iter().zip(&available).any(|(need, free)| need > free) {
                return Ok(CacheSizing::CandidateFits(false));
            }
            // Reserve the minimum serving footprint before approving pool registration.
            capacities(
                cores,
                &available,
                active as u64,
                width,
                page_tokens,
                ceiling,
                |_, _| Some(0),
            )?;
            let host = host_budget_for(host_future).map_err(|error| error.to_string());
            let budget = crate::offload::pool::Budget {
                host,
                devices: available
                    .iter()
                    .zip(&minimum)
                    .zip(&self.ranks)
                    .map(|((&available, &minimum), rank)| {
                        (available.saturating_sub(minimum), rank.integrated)
                    })
                    .collect(),
            };
            let uuids = self
                .ranks
                .iter()
                .map(|rank| crate::cuda::device_uuid(rank.device))
                .collect::<Result<Vec<_>>>()?;
            let cluster = self.cluster().map(|cluster| cluster.world);
            let attachment = crate::offload::pool::start(
                &mut self.offload,
                flare_selene::pool::PoolBuilder {
                    options: pool,
                    identity: super::model::offload_identity(&self.server_config)?,
                    geometry: &geometry,
                    gpu_uuids: uuids,
                    registration_context: self.ranks[0].context as usize,
                    budget,
                    peers,
                    disk: options.prefix_cache.disk.is_some()
                        && options.prefix_cache.disk_limit != Some(0),
                },
                progress,
                |approved| match cluster {
                    Some(world) => Ok(agree.pool_approved(approved, world)?),
                    None => Ok(true),
                },
            );
            let charges = match attachment {
                Ok(charges) => charges,
                Err(crate::Error::Execution(crate::ExecutionError::Capacity(_))) if can_decline_locally => {
                    return Ok(CacheSizing::CandidateFits(false));
                }
                Err(error) => return Err(error),
            };
            for ((available, charge), rank) in available.iter_mut().zip(charges).zip(&self.ranks) {
                *available = available.saturating_sub(charge);
                if rank.integrated {
                    pool_host_charge = pool_host_charge.saturating_add(charge);
                }
            }
        }
        // Reserve per-rank memory for `Prepare async transfers` (GPU MMU page tables and streams
        // on discrete GPUs; full `HOST_POOL + bounce_pool + page_tables + margin` on unified-DRAM
        // integrated GPUs, coordinated with `host_future` / prefix-cache offload) before sizing
        // `DEVICE_POOL` and KV caches so `Start server` cannot OOM.
        let has_async_transfers = cores.iter().any(|core| {
            core.execution
                .as_ref()
                .is_some_and(|exec| !exec.async_transfers.is_empty())
        });
        let draft_page_offset = draft_page_offset(&contract);
        let host_vmm_supported =
            host_vmm_supported_for_cores(&self.ranks, cores, zero_kv, options.kv_cache_extend);
        let used_host_before_async = host_future
            .saturating_add(pool_host_charge)
            .saturating_add(embedding_memory.total());
        let host_ram_before_async = if host_vmm_supported {
            host_budget_for(used_host_before_async)?
        } else {
            0
        };
        let min_kv_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            let execution_rows = 1 + active as u64 * width;
            let mut reserve_vec = Vec::with_capacity(cores.len());
            for core in cores.iter() {
                let req = row_backing_bytes(core, execution_rows)?
                    .checked_add(bytes(core, 1, minimum_pages)?)
                    .ok_or_else(|| invalid("minimum cache footprint overflow"))?;
                reserve_vec.push(req);
            }
            reserve_vec
        } else {
            Vec::new()
        };
        let min_pool_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            cores
                .iter()
                .map(min_device_pool_bytes)
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let auto_floor_pages = if zero_kv {
            0
        } else {
            super::policy::discrete_auto_kv_floor_pages(
                context,
                page_width,
                draft_page_offset,
                active as u64,
                ceiling.map(|c| c.maximum),
                extent,
            )
        };
        let total_host_ram = crate::async_transfer::worker::total_host_ram_bytes();
        let rank_integrated: Vec<bool> = self.ranks.iter().map(|r| r.integrated).collect();
        let discrete_ranks = rank_integrated.iter().filter(|&&i| !i).count();
        let (mut discrete_avail, discrete_total) = if discrete_ranks > 0 {
            async_transfer_host_ram(host_future, options.pool_ram_limit.is_none())
        } else {
            (0, total_host_ram)
        };
        #[cfg(windows)]
        if discrete_ranks > 0 && has_async_transfers {
            let physical = host_ram_bytes().map(|s| s.free);
            for (rank, core) in self.ranks.iter().zip(cores.iter()) {
                if rank.integrated
                    || core
                        .execution
                        .as_ref()
                        .is_none_or(|e| e.async_transfers.is_empty())
                {
                    continue;
                }
                let non_local = rank
                    .wddm_adapter
                    .get_or_init(|| super::wddm::Adapter::open(rank.device))
                    .as_ref()
                    .and_then(|adapter| adapter.non_local_memory());
                if options.pool_ram_limit.is_none() {
                    discrete_avail = wddm_host_budget(discrete_avail, host_future, non_local);
                }
                let mib = |v: Option<u64>| {
                    v.map_or_else(|| "unavailable".into(), |b| format!("{} MiB", b >> 20))
                };
                if !probe {
                    eprintln!(
                        "GPU {} pinned host memory: physical available {}, WDDM non-local budget {}, process usage {}",
                        rank.device,
                        mib(physical),
                        mib(non_local.map(|b| b.0)),
                        mib(non_local.map(|b| b.1))
                    );
                }
            }
        }
        // Evaluate post-`DEVICE_POOL` / post-async-reserve VRAM KV capacity and delegate the
        // discrete host-RAM waterfall to `policy::plan_discrete_host_memory`.
        let device_totals: Vec<u64> = observations.iter().map(|obs| obs.total).collect();
        let post_pool_vram_estimate = if !zero_kv
            && discrete_ranks > 0
            && host_vmm_supported
            && has_spillable_kv_plane(cores)
        {
            estimate_post_pool_vram_kv_pages(
                cores,
                &available,
                &device_totals,
                &rank_integrated,
                active as u64,
                width,
                page_tokens,
                page_width,
                minimum_pages,
                ceiling,
                discrete_avail,
                discrete_total,
                options,
            )?
        } else {
            auto_floor_pages
        };
        let discrete_host_plan = if discrete_ranks > 0 && !zero_kv {
            let async_wanted = if has_async_transfers {
                async_transfer_host_wanted_bytes(
                    cores,
                    &rank_integrated,
                    discrete_avail,
                    discrete_total,
                    options.pool_ram_limit,
                )
            } else {
                0
            };
            let waterfall_host_free = if has_async_transfers {
                discrete_avail
            } else {
                host_ram_before_async
            };
            Some(super::policy::plan_discrete_host_memory(
                super::policy::DiscreteHostMemoryRequest {
                    host_ram_free: waterfall_host_free,
                    host_ram_total: discrete_total,
                    apply_host_reserve: false,
                    wddm_non_local_budget: None,
                    fixed_mapped_host: 0,
                    local_ranks: discrete_ranks as u64,
                    vram_kv_pages: post_pool_vram_estimate,
                    kv_max_pages: ceiling.map_or(extent, |limit| limit.maximum.min(extent)),
                    page_width,
                    kv_floor_pages: auto_floor_pages,
                    spillable_bytes_per_page_per_rank: spillable_kv_bytes_per_page(cores),
                    kv_extend_mode: options.kv_cache_extend,
                    host_vmm_supported,
                    has_spillable_kv: has_spillable_kv_plane(cores),
                    async_host_pool_wanted_bytes: async_wanted,
                    embedding: super::policy::EmbeddingProfile::default(),
                    explicit_embedding_storage: None,
                    explicit_embedding_cache_bytes: None,
                    explicit_resident_scales: None,
                    no_embedding_prefetch: false,
                },
            ))
        } else {
            None
        };
        let auto_kv_spill_needed = options.kv_cache_extend == KvCacheExtend::Auto
            && discrete_host_plan.is_some_and(|plan| plan.kv_extend_active);
        let mut async_transfer_host_total = 0u64;
        let async_transfer_host_caps = if has_async_transfers {
            if discrete_ranks > 0
                && options.pool_ram_limit.is_none()
                && let Some(plan) = discrete_host_plan
            {
                discrete_avail = plan.async_host_pool_budget_bytes;
            }
            let mut caps = Vec::with_capacity(cores.len());
            for (idx, ((avail, rank), core)) in available
                .iter_mut()
                .zip(&self.ranks)
                .zip(cores.iter())
                .enumerate()
            {
                let (ram_avail, ram_total, local_ranks) = if rank.integrated {
                    (
                        avail.saturating_sub(
                            min_kv_reserve[idx].saturating_add(min_pool_reserve[idx]),
                        ),
                        total_host_ram,
                        1,
                    )
                } else {
                    (discrete_avail, discrete_total, discrete_ranks)
                };
                let planned = async_transfer_device_reserve(
                    core,
                    ram_avail,
                    ram_total,
                    local_ranks,
                    options.pool_ram_limit,
                    rank.integrated,
                );
                *avail = avail.saturating_sub(planned.device_reserve);
                async_transfer_host_total =
                    async_transfer_host_total.saturating_add(planned.host_reserve);
                caps.push(planned.host_cap);
            }
            caps
        } else {
            vec![0; cores.len()]
        };
        let capture_layout = capture
            .then(|| flare_selene::Layout::new(&geometry))
            .transpose()?;
        let capture_cost = |is_integrated: bool, pages, host_free| {
            let Some(layout) = &capture_layout else {
                return Some(0);
            };
            let shared = if is_integrated { integrated } else { 0 };
            capture_growth(
                layout,
                capture_chain_pages(pages, max_sequence_pages?),
                tier_host,
                host_free,
                shared,
            )
        };
        let capture_host_free = |integrated_pools| {
            if capture {
                host_budget_for(
                    host_future
                        .saturating_add(pool_host_charge)
                        .saturating_add(async_transfer_host_total)
                        .saturating_add(integrated_pools),
                )
            } else {
                Ok(0)
            }
        };
        // Capture growth and host-VMM KV backing draw on the same remaining host RAM. Capture
        // records at most one sequence chain, so its largest growth is withheld from the
        // host-VMM budget and capture sizing keeps its own check against that RAM.
        let capture_host_reserve = match (&capture_layout, max_sequence_pages) {
            (Some(layout), Some(max_sequence_pages)) => capture_host_growth(
                layout,
                capture_chain_pages(
                    ceiling.map_or(extent, |limit| limit.maximum.min(extent)),
                    max_sequence_pages,
                ),
                tier_host,
            )
            .ok_or_else(|| invalid("capture buffer size overflow"))?,
            _ => 0,
        };
        let host_ram_avail = if host_vmm_supported {
            host_budget_for(used_host_before_async.saturating_add(async_transfer_host_total))?
                .saturating_sub(capture_host_reserve)
        } else {
            0
        };
        let l0_eligible = host_vmm_supported
            && has_spillable_kv_plane(cores)
            && host_ram_avail > 0
            && host_ram_before_async > 0
            && (options.kv_cache_extend != KvCacheExtend::Auto || auto_kv_spill_needed);
        let l0_reserve_pages = if zero_kv {
            0
        } else {
            online_l0_reserve_pages(OnlineL0Reserve {
                extend: options.kv_cache_extend,
                eligible: l0_eligible,
                context,
                active: active as u64,
                physical_page_tokens: page_tokens,
                logical_page_tokens: page_width,
                draft_page_offset,
                virtual_pages: extent,
                ceiling,
            })?
        };
        let desired_l0_kv_reserve = if !device_pool_names.is_empty() {
            let execution_rows = 1 + active as u64 * width;
            let mut reserve_vec = Vec::with_capacity(cores.len());
            for core in cores.iter() {
                let req = row_backing_bytes(core, execution_rows)?
                    .checked_add(bytes(core, 1, l0_reserve_pages)?)
                    .ok_or_else(|| invalid("online L0 KV cache footprint overflow"))?;
                reserve_vec.push(req);
            }
            reserve_vec
        } else {
            Vec::new()
        };
        let execution = 1 + active as u64 * width;
        // Bound GPU page-table VRAM by the maximum number of owner ranks whose spillable KV
        // planes and continuation-row aliases map into any single destination GPU.
        let host_pt_budget = incoming_host_pt_budget(&self.ranks, cores, execution);
        // Size, agree cluster-wide, and map any `Capacity::DEVICE_POOL` allocations before
        // choosing the final KV page count. Reserve the KV target across local ranks and
        // preserve the mandatory footprint of every pool.
        let mut agreed_pools = Vec::new();
        let mut device_pool_integrated_bytes = 0u64;
        if !device_pool_names.is_empty() {
            let per_pool_bounds = collect_device_pool_bounds(cores, &device_pool_names)?;
            let integrated_min = self
                .ranks
                .iter()
                .zip(&min_pool_reserve)
                .filter(|(rank, _)| rank.integrated)
                .fold(0u64, |total, (_, &bytes)| total.saturating_add(bytes));
            let pool_host_free = capture_host_free(integrated_min)?;
            let preferred_reserve = compute_preferred_kv_reserve(
                cores,
                &available,
                &min_pool_reserve,
                &min_kv_reserve,
                active as u64,
                width,
                page_tokens,
                contract.cache.page_tokens as u64,
                minimum_pages,
                ceiling,
                preferred_tokens,
                |rank, pages| capture_cost(self.ranks[rank].integrated, pages, pool_host_free),
            )?;
            let pinned_tokens_floor = if zero_kv {
                vec![0; cores.len()]
            } else {
                pinned_tokens_kv_floor(
                    cores,
                    options.kv_cache_extend,
                    host_vmm_supported,
                    execution,
                    minimum_pages,
                    page_width,
                    extent,
                    ceiling,
                    &host_pt_budget,
                    |rank, pages| {
                        capture_cost(self.ranks[rank].integrated, pages, pool_host_free)
                    },
                )?
            };
            let device_totals: Vec<u64> = observations.iter().map(|obs| obs.total).collect();
            let LocalDevicePools {
                sizes: local_pools,
                alignments: pool_alignments,
                minimums: pool_minimums,
            } = match size_local_device_pools(
                &device_pool_names,
                &per_pool_bounds,
                &available,
                &device_totals,
                &min_kv_reserve,
                &preferred_reserve,
                Some(&desired_l0_kv_reserve),
                Some(&pinned_tokens_floor),
                options.pool_vram_limit,
            ) {
                Ok(pools) => pools,
                Err(DevicePoolFitError::Insufficient { .. }) if can_decline_locally => {
                    return Ok(CacheSizing::CandidateFits(false));
                }
                Err(DevicePoolFitError::Insufficient {
                    pool_name,
                    min_pool,
                    chosen,
                }) => {
                    return Err(invalid(format!(
                        "device pool {pool_name} requires at least {} MiB, but only {} MiB are available",
                        min_pool >> 20,
                        chosen >> 20,
                    )));
                }
                Err(DevicePoolFitError::Fatal(err)) => return Err(err),
            };
            agreed_pools = if probe {
                local_pools.clone()
            } else {
                agree.device_pools(&local_pools)?
            };
            validate_agreed_device_pools(
                &agreed_pools,
                &local_pools,
                &pool_minimums,
                &pool_alignments,
            )?;
            let per_rank = agreed_pools
                .iter()
                .try_fold(0u64, |total, &pool| total.checked_add(pool))
                .ok_or_else(|| invalid("agreed device pool footprint overflow"))?;
            for (budget, rank) in available.iter_mut().zip(&self.ranks) {
                *budget = budget.saturating_sub(per_rank);
                if rank.integrated {
                    device_pool_integrated_bytes =
                        device_pool_integrated_bytes.saturating_add(per_rank);
                }
            }
        }
        let host_growth = capture_host_free(device_pool_integrated_bytes)?;
        let replicated_kv_allocs = replicated_kv_allocations(cores, &contract);
        if automatic {
            // Multi-host proposals can shrink through agreement. A local rank checks the
            // mandatory floor first. Single-host probes can check the shared target directly.
            let pages = if probe && self.cluster().is_some() {
                minimum_pages
            } else {
                target_pages.max(minimum_pages)
            };
            let mut fits = automatic_concurrency_candidate_fits(
                cores,
                &available,
                &replicated_kv_allocs,
                AutomaticConcurrencyFitRequest {
                    execution_rows,
                    pages,
                    minimum_pages,
                    extend: options.kv_cache_extend,
                    zero_kv,
                    host_vmm_supported,
                    page_width,
                    virtual_pages: extent,
                    ceiling,
                    host_ram_available: host_ram_avail,
                    local_ranks: self.ranks.len(),
                    host_pt_budget: &host_pt_budget,
                },
                |idx, p| capture_cost(self.ranks[idx].integrated, p, host_growth),
            )?;
            if probe {
                return Ok(CacheSizing::CandidateFits(fits));
            }
            if let Some(cluster) = self.cluster() {
                fits = agree.all_ranks_accept(fits, cluster.world)?;
            }
            if !fits {
                return Ok(CacheSizing::CandidateFits(false));
            }
        }
        for (pool_name, agreed_bytes) in device_pool_names.iter().zip(agreed_pools) {
            let mapped = usize::try_from(agreed_bytes)
                .map_err(|_| invalid("device pool size exceeds usize"))?;
            for (rank, core) in self.ranks.iter_mut().zip(cores.iter_mut()) {
                let alloc = core
                    .allocations
                    .iter_mut()
                    .find(|a| a.name == *pool_name)
                    .unwrap();
                alloc.nbytes = mapped;
                unsafe {
                    rank.map_device_pool(alloc, mapped)?;
                }
                if let Some(exec) = core.execution.as_mut() {
                    for buf in &mut exec.buffers {
                        if buf
                            .reference
                            .as_ref()
                            .is_some_and(|r| r.allocation == *pool_name && r.offset == 0)
                        {
                            resize_device_pool_buffer(buf, agreed_bytes);
                        }
                    }
                }
            }
        }
        let capture_reserve = |rank: usize, pages: u64| -> Option<u64> {
            capture_cost(self.ranks[rank].integrated, pages, host_growth)
        };
        let (mut local_rows, local_device_pages, _) = capacities(
            cores,
            &available,
            active as u64,
            width,
            page_tokens,
            ceiling,
            capture_reserve,
        )?;
        let host_kv_plan = if !zero_kv && options.kv_cache_extend != KvCacheExtend::Off {
            converge_host_kv_plan(
                cores,
                &available,
                &replicated_kv_allocs,
                HostKvPlanRequest {
                    extend: options.kv_cache_extend,
                    initial_device_pages: local_device_pages,
                    initial_rows: local_rows,
                    active: active as u64,
                    width,
                    page_tokens,
                    page_width,
                    virtual_pages: extent,
                    ceiling,
                    auto_floor_pages,
                    host_ram_available: host_ram_avail,
                    local_ranks: self.ranks.len(),
                    host_pt_budget,
                    host_vmm_supported,
                },
                capture_reserve,
            )?
        } else {
            HostKvPlan {
                device_pages: local_device_pages,
                host_pages: 0,
                total_rows: local_rows,
                host_bytes_per_rank: 0,
                cluster_host_bytes: 0,
                device_page_table_bytes: 0,
                limiting: None,
            }
        };
        local_rows = host_kv_plan.total_rows;
        let local_pages = host_kv_plan.device_pages + host_kv_plan.host_pages;
        // Fewer pages only shrink KV, and fewer rows only the snapshot slots aliased into it, so
        // the smallest capacity any rank can back fits every rank. Snapshot rows need no
        // dedicated backing; the alias layout below rejects rows the agreed pages cannot back.
        let (rows, pages) = agree.caches((local_rows, local_pages))?;
        let local_device_pages = host_kv_plan.device_pages.min(pages);
        let cluster_device_pages = agree.device_pages(local_device_pages)?.min(pages);
        let limiting = if let Some(host_limit) =
            host_kv_plan.limiting.filter(|_| local_device_pages < pages)
        {
            host_limit.to_owned()
        } else if ceiling.is_some_and(|limit| pages == limit.maximum) {
            match options.kv_cache_limit {
                KvCacheLimit::Tokens(_) => "token limit".into(),
                mode => mode.to_string(),
            }
        } else if pages == extent {
            "prepared extent".into()
        } else {
            "memory".into()
        };
        let gib = |values: &[u64]| {
            let format = |n: u64| format!("{:.2}", n as f64 / (1u64 << 30) as f64);
            let low = format(*values.iter().min().unwrap());
            let high = format(*values.iter().max().unwrap());
            if low == high {
                low
            } else {
                format!("{low}–{high}")
            }
        };
        let mut summary = format!(
            "per GPU: {} GiB loaded · {} GiB cache budget",
            gib(&loaded_bytes),
            gib(&available),
        );
        match options
            .memory_limit
            .unwrap_or(MemoryLimit::Reserve(reserve - HEADROOM_BYTES))
        {
            MemoryLimit::Reserve(0) => {}
            MemoryLimit::Reserve(bytes) => {
                summary.push_str(&format!(" · reserve {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Bytes(bytes) => {
                summary.push_str(&format!(" · limit {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Fraction(fraction) => {
                summary.push_str(&format!(" · limit {}% of GPU memory", fraction * 100.0));
            }
        }
        match options.kv_cache_limit {
            KvCacheLimit::Auto if integrated > 0 => {
                summary.push_str(&format!(" · KV auto-capped at {active} contexts"));
            }
            KvCacheLimit::Auto | KvCacheLimit::Memory => {}
            KvCacheLimit::Tokens(tokens) => {
                summary.push_str(&format!(" · KV target {tokens} tokens"))
            }
            KvCacheLimit::Context => summary.push_str(" · KV capped at 1 context"),
            KvCacheLimit::Concurrency => {
                summary.push_str(&format!(" · KV capped at {active} contexts"));
            }
        }
        if !zero_kv
            && options.kv_cache_extend != KvCacheExtend::Off
            && (options.kv_cache_extend != KvCacheExtend::Auto || local_device_pages < pages)
        {
            summary.push_str(&format!(" · KV extend {}", options.kv_cache_extend));
        }
        if rows > local_rows || pages > local_pages || rows < execution {
            return Err(invalid(
                "ranks agreed on a cache capacity this rank cannot back",
            ));
        }
        let planned_offload_host = if capture {
            let layout = capture_layout.as_ref().unwrap();
            let chain_bytes = capture_chain_pages(pages, max_sequence_pages.unwrap())
                .saturating_add(layout.row_slots() as u64)
                .saturating_mul(layout.page_record_bytes);
            Some(tier_host.max(chain_bytes))
        } else if cfg.enabled() {
            Some(tier_host.saturating_sub(cfg.memory_bytes.unwrap_or(0)))
        } else {
            None
        };
        if zero_kv {
            summary.push_str(&format!(" · {rows} state rows"));
        } else if local_device_pages < pages {
            summary.push_str(&format!(
                " · {local_device_pages} VRAM + {} host-RAM KV pages · {} shared snapshot slots",
                pages - local_device_pages,
                rows - execution
            ));
        } else {
            summary.push_str(&format!(
                " · {pages} KV pages · {} shared snapshot slots",
                rows - execution
            ));
        }
        #[cfg(target_os = "linux")]
        let meminfo_warning = if self.ranks.iter().any(|rank| rank.integrated) {
            LinuxMemInfo::read().and_then(|info| {
                append_integrated_meminfo(&mut summary, info, limiting == "memory")
            })
        } else {
            None
        };
        progress.phase("Plan cache", None).finish(summary);
        #[cfg(target_os = "linux")]
        if let Some(warning) = meminfo_warning {
            eprintln!("{warning}");
        }
        let capacity_publication = unsafe {
            if zero_kv {
                self.allocate_state_rows_capacity(cores, progress, rows)?
            } else {
                self.allocate_cache_capacity(
                    cores,
                    progress,
                    &contract,
                    &replicated_kv_allocs,
                    codec_layout,
                    cfg.compression,
                    rows,
                    pages,
                    local_device_pages,
                    cluster_device_pages,
                    execution,
                    &limiting,
                    host_ram_avail,
                )?
            }
        };
        Ok(CacheSizing::Allocated(PlannedHostBudgets {
            offload_host: planned_offload_host,
            max_sequence_pages,
            async_transfer_host_caps,
            capacity_publication,
        }))
    }

    /// Allocate only `Capacity::STATE_ROWS` storage for zero-KV models, leaving
    /// `ExecutionManifest.cache` as `None` and publishing `[rows, 0]` to `memory_capacity`.
    unsafe fn allocate_state_rows_capacity(
        &mut self,
        cores: &mut [Core],
        progress: &StartupProgress,
        rows: u64,
    ) -> Result<PendingCapacityPublication> {
        let mut gpu_bytes = 0u64;
        for core in cores.iter_mut() {
            gpu_bytes += row_backing_bytes(core, rows)?;
            for allocation in &mut core.allocations {
                if let Some(sizing) = allocation.sizing.as_ref() {
                    if sizing.capacity == 2 {
                        continue;
                    }
                    if sizing.capacity != 0 {
                        return Err(invalid("zero-KV model cannot declare KV page allocations"));
                    }
                    allocation.nbytes =
                        (rows * sizing.unit_bytes).div_ceil(allocation.alignment as u64) as usize
                            * allocation.alignment;
                }
            }
            for buffer in &mut core.execution.as_mut().unwrap().buffers {
                if buffer.name == "state_pool" {
                    buffer.shape[0] = rows;
                    buffer.nbytes = rows * buffer.shape[1];
                }
            }
        }
        let phase = progress.phase("Allocate state", Some(gpu_bytes));
        for (rank, core) in self.ranks.iter_mut().zip(cores.iter()) {
            phase.check_cancelled()?;
            unsafe {
                rank.allocate_state_rows_only(core, rows)?;
            }
        }
        let mut capacity_targets = Vec::with_capacity(self.ranks.len());
        for (rank, core) in self.ranks.iter_mut().zip(cores.iter_mut()) {
            rank.cache = None;
            let binding = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| b.dtype == "int64" && b.shape == [2] && b.nbytes == 16)
                .ok_or_else(|| invalid("model lacks runtime memory capacity binding"))?;
            let reference = binding
                .reference
                .as_ref()
                .ok_or_else(|| invalid("memory capacity lacks a storage reference"))?;
            let address = rank.allocations[&reference.allocation].address + reference.offset;
            capacity_targets.push(address);
            rank.execution = core.execution.clone();
        }
        for core in cores {
            for allocation in &mut core.allocations {
                allocation.sizing = None;
            }
        }
        self.server_config["state_rows"] = (rows - 1).into();
        self.server_config["snapshots"] = 0u64.into();
        self.server_config["pages"] = 0u64.into();
        phase.finish(format!(
            "{:.1} GiB · {rows} state rows",
            gpu_bytes as f64 / (1u64 << 30) as f64,
        ));
        Ok(PendingCapacityPublication {
            targets: capacity_targets,
            values: [rows, 0],
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn allocate_cache_capacity(
        &mut self,
        cores: &mut [Core],
        progress: &StartupProgress,
        contract: &crate::model::PreparedContract,
        replicated_allocs: &std::collections::HashSet<String>,
        codec_layout: Option<&CodecLayout>,
        compression: crate::offload::KvCompression,
        rows: u64,
        pages: u64,
        local_device_pages: u64,
        cluster_device_pages: u64,
        execution: u64,
        limiting: &str,
        host_ram_avail: u64,
    ) -> Result<PendingCapacityPublication> {
        let snapshots = rows - execution;
        // Scheduler page ids count the model contract's tokens per page, which
        // exceeds the physical page when pages are sharded across ranks.
        let logical_page_tokens = contract.cache.page_tokens as u64;
        let mut geometry = cores
            .iter()
            .map(|core| cache_geometry(core, logical_page_tokens, rows, pages, codec_layout))
            .collect::<Result<Vec<_>>>()?;
        for g in &mut geometry {
            g.placement = compression;
        }
        let mut layouts = cores
            .iter()
            .zip(&geometry)
            .map(|(core, geometry)| {
                let alignment = |name: &str| {
                    core.allocations
                        .iter()
                        .find(|a| a.name == name)
                        .unwrap()
                        .alignment as u64
                };
                super::cache_memory::Layout::new(
                    geometry,
                    rows - snapshots,
                    &geometry
                        .planes
                        .iter()
                        .map(|p| alignment(&p.name))
                        .collect::<Vec<_>>(),
                    alignment(&geometry.row.name),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let pinned_planes = cores
            .iter()
            .zip(&geometry)
            .map(|(core, g)| super::cache_memory::pinned_kv_planes(core, g))
            .collect::<Result<Vec<_>>>()?;
        let (original, planned) = super::cache_memory::compact_cache_layouts(
            &self.ranks,
            &geometry,
            &mut layouts,
            execution,
            super::cache_memory::local_handle_limit(std::env::consts::OS, self.cluster().is_some()),
            (local_device_pages < pages).then_some(local_device_pages),
            &pinned_planes,
        )?;
        if original != planned {
            progress.phase("Place cache backing", None).finish(format!(
                "{original} → {planned} estimated VMM handles across {} local GPUs",
                self.ranks.len(),
            ));
        }
        let mut aliases = vec![u32::MAX..0; snapshots as usize];
        for layout in &layouts {
            for (union, range) in aliases.iter_mut().zip(&layout.aliases) {
                if !range.is_empty() {
                    union.start = union.start.min(range.start);
                    union.end = union.end.max(range.end);
                }
            }
        }
        for range in &mut aliases {
            if range.start >= range.end {
                *range = 0..0;
            }
        }
        for geometry in &mut geometry {
            geometry.snapshot_pages = aliases.clone();
        }
        let mut gpu_bytes = 0;
        for core in cores.iter_mut() {
            gpu_bytes += row_backing_bytes(core, rows - snapshots)? + bytes(core, 1, pages)?;
            for allocation in &mut core.allocations {
                if let Some(sizing) = allocation.sizing.as_ref() {
                    if sizing.capacity == 2 {
                        continue;
                    }
                    let units = if sizing.capacity == 0 { rows } else { pages };
                    allocation.nbytes =
                        (units * sizing.unit_bytes).div_ceil(allocation.alignment as u64) as usize
                            * allocation.alignment;
                }
            }
            for buffer in &mut core.execution.as_mut().unwrap().buffers {
                let Some(reference) = &buffer.reference else {
                    continue;
                };
                let allocation = core
                    .allocations
                    .iter()
                    .find(|a| a.name == reference.allocation)
                    .unwrap();
                if buffer.name == "state_pool" {
                    buffer.shape[0] = rows;
                    buffer.nbytes = rows * buffer.shape[1];
                } else if contract.cache.regions.iter().any(|r| {
                    r.storage.buffer == buffer.name
                        && matches!(
                            r.kind,
                            crate::model::contract::HistoryKind::PagedKeyValue
                                | crate::model::contract::HistoryKind::PagedLatent
                        )
                }) {
                    let unit = buffer.nbytes / buffer.shape[0];
                    if reference.offset != 0
                        || pages
                            .checked_mul(unit)
                            .is_none_or(|end| end > allocation.nbytes as u64)
                    {
                        return Err(invalid("paged history view exceeds physical cache backing"));
                    }
                    buffer.shape[0] = pages;
                    buffer.nbytes = pages * unit;
                }
            }
        }
        let mut total_device_bytes = 0u64;
        for layout in &layouts {
            let (dev, _) = layout.tier_bytes();
            total_device_bytes += dev;
        }
        let planned_host_bytes = super::cache_memory::planned_physical_host_bytes(
            &geometry,
            &layouts,
            replicated_allocs,
            self.ranks.len() as u64,
        )?;
        if local_device_pages < pages && planned_host_bytes > host_ram_avail {
            return Err(crate::Error::admission(
                crate::AdmissionError::Capacity,
                format!(
                    "post-compaction host KV cache ({:.2} GiB) exceeds available host RAM ({:.2} GiB)",
                    planned_host_bytes as f64 / (1u64 << 30) as f64,
                    host_ram_avail as f64 / (1u64 << 30) as f64,
                ),
            ));
        }
        let mut total_host_bytes = planned_host_bytes;
        let phase = progress.phase("Allocate cache", Some(total_device_bytes + total_host_bytes));
        unsafe {
            NativeResources::allocate_shared_caches_across_ranks(
                &mut self.ranks,
                cores,
                &geometry,
                &layouts,
                replicated_allocs,
                &phase,
            )?;
        }
        let mut physical_host_bytes = 0u64;
        for rank in &self.ranks {
            if let Some(plan) = rank.shared_cache_plan.as_ref() {
                for chunk in &plan.chunks {
                    if chunk.tier == super::cache_memory::ChunkTier::Host && !chunk.read_only {
                        physical_host_bytes = physical_host_bytes.saturating_add(chunk.bytes);
                    }
                }
            }
        }
        total_host_bytes = physical_host_bytes;
        // Record cache geometry and resolve each rank's `memory_capacity` target;
        // the 16-byte `[rows, pages]` upload runs in `publish_cache_capacities` after
        // payload readers have joined and relocations have completed.
        let mut capacity_targets = Vec::with_capacity(self.ranks.len());
        for ((rank, core), geometry) in self.ranks.iter_mut().zip(cores.iter_mut()).zip(geometry) {
            rank.cache = Some(geometry);
            let binding = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| b.dtype == "int64" && b.shape == [2] && b.nbytes == 16)
                .ok_or_else(|| invalid("model lacks runtime memory capacity binding"))?;
            let reference = binding
                .reference
                .as_ref()
                .ok_or_else(|| invalid("memory capacity lacks a storage reference"))?;
            let address = rank.allocations[&reference.allocation].address + reference.offset;
            capacity_targets.push(address);
            rank.execution = core.execution.clone();
        }
        for core in cores {
            for allocation in &mut core.allocations {
                allocation.sizing = None;
            }
        }
        self.server_config["state_rows"] = (rows - 1).into();
        self.server_config["snapshots"] = snapshots.into();
        self.server_config["pages"] = pages.into();
        self.server_config["device_pages"] = cluster_device_pages.into();
        if total_host_bytes > 0 {
            phase.finish(format!(
                "{:.1} GiB VRAM + {:.1} GiB host RAM · {} KV tokens ({} VRAM + {} host RAM) · {snapshots} shared snapshot slots · limited by {limiting}",
                total_device_bytes as f64 / (1u64 << 30) as f64,
                total_host_bytes as f64 / (1u64 << 30) as f64,
                pages * logical_page_tokens,
                local_device_pages * logical_page_tokens,
                (pages - local_device_pages) * logical_page_tokens,
            ));
        } else {
            phase.finish(format!(
                "{:.1} GiB · {} KV tokens · {snapshots} shared snapshot slots · limited by {limiting}",
                gpu_bytes as f64 / (1u64 << 30) as f64,
                pages * logical_page_tokens,
            ));
        }
        Ok(PendingCapacityPublication {
            targets: capacity_targets,
            values: [rows, pages],
        })
    }

    /// Publish negotiated `[rows, pages]` capacities into every rank's `memory_capacity`
    /// binding after all payload readers have joined and payload relocations have completed.
    pub(super) unsafe fn publish_cache_capacities(
        &self,
        publication: &PendingCapacityPublication,
    ) -> Result<()> {
        for (rank, &address) in self.ranks.iter().zip(&publication.targets) {
            unsafe {
                rank.driver.check(
                    "cuCtxSetCurrent",
                    (rank.driver.context_set)(rank.context),
                )?;
                rank.driver.check(
                    "cuMemcpyHtoD_v2",
                    (rank.driver.upload)(address, publication.values.as_ptr().cast(), 16),
                )?;
            }
        }
        Ok(())
    }
}

/// Codec fields name execution buffers. Each rank binds those views to its own allocations.
fn codec_fields(core: &Core, layout: &CodecLayout) -> Option<Vec<CodecField>> {
    if layout.revision != 1 {
        return None;
    }
    let buffers: HashMap<_, _> = core
        .execution
        .as_ref()?
        .buffers
        .iter()
        .map(|buffer| (buffer.name.as_str(), buffer))
        .collect();
    let units: HashMap<_, _> = core
        .allocations
        .iter()
        .filter_map(|a| Some((a.name.as_str(), a.sizing.as_ref()?.unit_bytes)))
        .collect();
    layout
        .fields
        .iter()
        .map(|field| {
            let view = buffers.get(field.buffer.as_str())?;
            let reference = view.reference.as_ref()?;
            let offset = reference.offset.checked_add(field.offset)?;
            let unit = *units.get(reference.allocation.as_str())?;
            if field.offset.checked_add(field.length)? > view.nbytes
                || offset.checked_add(field.length)? > unit
            {
                return None;
            }
            Some(CodecField {
                buffer: reference.allocation.clone(),
                offset,
                length: field.length,
                encoding: field.encoding,
            })
        })
        .collect()
}

/// Update an execution buffer view whose backing allocation is a runtime-sized `DEVICE_POOL`
/// to match the agreed physical byte count while preserving trailing row dimensions.
fn resize_device_pool_buffer(buf: &mut super::protobuf::wire::Buffer, agreed_bytes: u64) {
    let elem_bytes = match buf.dtype.as_str() {
        "uint8" | "int8" | "bool" | "float8_e4m3fn" | "float8_e5m2" => 1u64,
        "float16" | "bfloat16" | "int16" | "uint16" => 2u64,
        "float32" | "int32" | "uint32" => 4u64,
        "float64" | "int64" | "uint64" => 8u64,
        _ => 1u64,
    };
    let row_elems = buf.shape.get(1..).map_or(1u64, |tail| {
        tail.iter().copied().fold(1u64, u64::saturating_mul)
    });
    let row_bytes = row_elems.saturating_mul(elem_bytes).max(1);
    let units = agreed_bytes / row_bytes;
    buf.nbytes = units.saturating_mul(row_bytes);
    if !buf.shape.is_empty() {
        buf.shape[0] = units;
    }
}

/// The row plane and page planes of one rank in name order, read before
/// the sizing records are consumed. Peer allocations never carry sizing.
pub(super) fn cache_geometry(
    core: &Core,
    page_tokens: u64,
    rows: u64,
    pages: u64,
    layout: Option<&CodecLayout>,
) -> Result<CacheGeometry> {
    let mut row = None;
    let mut planes = Vec::new();
    for allocation in &core.allocations {
        let Some(sizing) = allocation.sizing.as_ref() else {
            continue;
        };
        let plane = Plane {
            name: allocation.name.clone(),
            address: allocation
                .address
                .ok_or_else(|| invalid("runtime-sized allocation lacks an address"))?,
            unit_bytes: sizing.unit_bytes,
        };
        if sizing.capacity == 0 {
            if row.replace(plane).is_some() {
                return Err(invalid(
                    "rank declares more than one continuation-row allocation",
                ));
            }
        } else if sizing.capacity == 1 {
            planes.push(plane);
        }
    }
    planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let codec_fields = match layout {
        Some(l) => codec_fields(core, l).ok_or_else(|| {
            invalid("core codec layout does not match its execution buffer views")
        })?,
        None => Vec::new(),
    };
    let geometry = CacheGeometry {
        placement: Default::default(),
        codec_fields,
        snapshot_pages: Vec::new(),
        page_tokens,
        page_capacity: pages,
        row_capacity: rows,
        row: row.ok_or_else(|| invalid("rank lacks a continuation-row allocation"))?,
        planes,
    };
    geometry.validate()?;
    Ok(geometry)
}

#[cfg(test)]
mod codec_layout_tests;

#[cfg(test)]
mod tests {
    use super::super::{
        format::{Allocation, Context, Memory},
        protobuf::wire::Sizing,
    };
    use super::*;

    /// `converge_host_kv_plan` for cores without replicated KV planes.
    fn converge_unreplicated(
        cores: &[Core],
        available: &[u64],
        req: HostKvPlanRequest,
        capture_reserve: impl Fn(usize, u64) -> Option<u64>,
    ) -> Result<HostKvPlan> {
        converge_host_kv_plan(cores, available, &std::collections::HashSet::new(), req, capture_reserve)
    }

    /// `automatic_concurrency_candidate_fits` for cores without replicated KV planes.
    fn candidate_fits_unreplicated(
        cores: &[Core],
        available: &[u64],
        req: AutomaticConcurrencyFitRequest<'_>,
        capture_reserve: impl Fn(usize, u64) -> Option<u64>,
    ) -> Result<bool> {
        automatic_concurrency_candidate_fits(cores, available, &std::collections::HashSet::new(), req, capture_reserve)
    }

    #[test]
    fn wddm_host_budget_respects_physical_and_non_local_headroom() {
        let gib = 1 << 30;
        assert_eq!(
            wddm_host_budget(20 * gib, gib, Some((16 * gib, 2 * gib))),
            13 * gib
        );
        assert_eq!(
            wddm_host_budget(7 * gib, gib, Some((16 * gib, 2 * gib))),
            7 * gib
        );
        assert_eq!(wddm_host_budget(20 * gib, gib, Some((gib, 2 * gib))), 0);
        assert_eq!(wddm_host_budget(20 * gib, 2 * gib, Some((gib, 0))), 0);
        assert_eq!(wddm_host_budget(20 * gib, gib, None), 20 * gib);
    }

    #[test]
    fn integrated_memory_includes_reclaimable_ram_but_not_swap() {
        let info = "MemFree: 1024 kB\nMemAvailable: 8388608 kB\nSwapFree: 16777216 kB\n";
        assert_eq!(shared_available(info, 16 << 30).unwrap(), 8 << 30);
        assert_eq!(shared_available(info, 4 << 30).unwrap(), 4 << 30);
        for invalid in [
            "MemFree: 1024 kB\nSwapFree: 16777216 kB\n",
            "MemAvailable: -1 kB",
            "MemAvailable: 1024 MB",
            "MemAvailable: 18446744073709551615 kB",
        ] {
            assert!(shared_available(invalid, usize::MAX).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_commit_adds_each_page_file_growth() {
        let entry = |next, total, maximum| PageFile {
            next_entry_offset: next,
            total_size: total,
            total_in_use: 0,
            peak_usage: 0,
            name: unsafe { std::mem::zeroed() },
            minimum_size: 0,
            maximum_size: maximum,
        };
        // Names follow each entry, so the second entry starts beyond the first one's size.
        let mut entries = vec![0u8; 64 + size_of::<PageFile>()];
        unsafe {
            entries.as_mut_ptr().cast::<PageFile>().write_unaligned(entry(64, 100, 300));
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 50, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), (200 + 30) * 4096);
        // A page file larger than its maximum contributes no growth, and the walk stops
        // at the returned length.
        unsafe {
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 90, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), 200 * 4096);
        assert_eq!(page_file_growth(&entries[..64], 4096), 200 * 4096);
        assert_eq!(page_file_growth(&[], 4096), 0);
        assert!(commit_available().unwrap() > 0);
    }

    #[test]
    fn serving_headroom_preserves_the_user_reserve() {
        assert_eq!(headroom(&serde_json::json!({}), None).unwrap(), 64 << 20);
        assert_eq!(
            headroom(&serde_json::json!({"reserve_bytes": 2u64 << 30}), None).unwrap(),
            (2 << 30) + (64 << 20)
        );
        for reserve in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("0"),
            serde_json::json!(null),
            serde_json::json!(u64::MAX),
        ] {
            assert!(headroom(&serde_json::json!({"reserve_bytes": reserve}), None).is_err());
        }
    }

    #[test]
    fn integrated_gpus_keep_host_memory_for_the_server_beyond_the_reserve() {
        let gib = 1u64 << 30;
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, false, false), 35 * gib);
        // Two GiB for the server and a twentieth of memory for the system.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, false), 27 * gib);
        assert_eq!(budget(40 * gib, 120 * gib, 0, true, false), 32 * gib);
        assert_eq!(budget(6 * gib, 120 * gib, 0, true, false), 0);
        // Explicit memory limit drops both the host server bytes and the 5% system reserve.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, true), 35 * gib);
        // Small integrated SoCs (<= 16 GiB) scale host headroom down to 64 MiB.
        assert_eq!(
            budget(4 * gib, 8 * gib, 0, true, false),
            4 * gib - ((64 << 20) + (8 * gib) / 20)
        );
    }

    #[test]
    fn integrated_offload_host_budget_matches_small_soc_scaling_and_explicit_limits() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let orin8 = MemorySnapshot {
            free: 3 * gib,
            total: 8 * gib,
        };
        // Default uses scaled 64 MiB + total/20 reserve.
        assert_eq!(
            integrated_offload_host_budget(orin8, 4 * gib, None, 512 * mib),
            3 * gib - 512 * mib - (64 * mib + (8 * gib) / 20)
        );
        // Explicit reserve replaces implicit host/system reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Reserve(256 * mib)),
                512 * mib
            ),
            3 * gib - 256 * mib - 512 * mib
        );
        // Explicit occupied cap bounds host supply by remaining cap without implicit reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Bytes(6 * gib)),
                512 * mib
            ),
            2 * gib - 512 * mib
        );

        // Disk-only offload on integrated GPUs stays bounded at two streaming windows
        // (`intake_slots(layout, 1)`) even when an explicit `--memory-limit` unlocks
        // extra unified memory, leaving the difference for GPU KV pages, while warm+disk
        // retains concurrency-scaled intake under the same explicit/SoC budget.
        let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 1 << 20)], 8 << 20)];
        let layout = flare_selene::Layout::new(&geometry).unwrap();
        let active = 16;
        let bounded =
            flare_selene::offload::intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
        let full =
            flare_selene::offload::intake_slots(&layout, active) as u64 * layout.page_record_bytes;
        assert!(bounded < full);
        let inputs = crate::offload::PrepareInputs {
            max_active: active,
            input_staging: 0,
            shard: None,
            integrated: true,
            max_sequence_pages: None,
        };
        let disk_only = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(0),
            disk: Some("records".into()),
            disk_limit: Some(10 * gib),
            ..Default::default()
        };
        let gb10 = MemorySnapshot {
            free: 90 * gib,
            total: 128 * gib,
        };
        let limit = Some(MemoryLimit::Bytes(100 * gib));
        let initial_disk_budget = integrated_offload_host_budget(gb10, 20 * gib, limit, 0);
        assert_eq!(initial_disk_budget, 80 * gib);
        let (disk_dev, disk_host) = disk_only
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, initial_disk_budget)
            .unwrap();
        assert_eq!(disk_host, bounded);
        let kv_budget =
            limited_budget(gb10, 20 * gib, limit, HEADROOM_BYTES, true, disk_dev + disk_host)
                .unwrap();
        assert_eq!(kv_budget, 80 * gib - (disk_dev + bounded));

        let warm_bytes = 64 * mib;
        let warm_and_disk = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(warm_bytes),
            ..disk_only
        };
        let orin_warm_budget = integrated_offload_host_budget(orin8, 4 * gib, None, warm_bytes);
        let (_, warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(warm_host, warm_bytes + bounded);
        let discrete_inputs = crate::offload::PrepareInputs {
            integrated: false,
            ..inputs
        };
        let (_, discrete_warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, discrete_inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(discrete_warm_host, warm_bytes + full);
    }

    #[test]
    fn occupied_limits_include_loaded_resources_and_use_total_capacity() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 40 * gib,
            total: 100 * gib,
        };
        let legacy = 5 * gib + HEADROOM_BYTES;
        assert_eq!(
            limited_budget(memory, 20 * gib, None, legacy, false, 0).unwrap(),
            35 * gib - HEADROOM_BYTES
        );
        // An explicit limit replaces the default reserve without adding hidden headroom.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                gib
            )
            .unwrap(),
            9 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Fraction(0.5)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Reserve(10 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        // Other processes still bound the physical supply, even when our cap is larger.
        let busy = MemorySnapshot {
            free: gib,
            ..memory
        };
        assert_eq!(
            limited_budget(
                busy,
                20 * gib,
                Some(MemoryLimit::Bytes(80 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            gib
        );
        assert_eq!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            0
        );
        assert!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib - 1)),
                legacy,
                false,
                0
            )
            .is_err()
        );
        assert!(
            limited_budget(
                memory,
                u64::MAX,
                Some(MemoryLimit::Bytes(u64::MAX)),
                legacy,
                false,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn integrated_budgets_charge_later_host_allocations_only_by_default() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 60 * gib,
            total: 100 * gib,
        };
        // Explicit limit uses exact loaded + future allocations without hidden reserves.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(40 * gib)),
                HEADROOM_BYTES,
                true,
                8 * gib
            )
            .unwrap(),
            12 * gib
        );
        // Without an explicit limit, retain default headroom, host allowance, and the 5% system share.
        assert_eq!(
            limited_budget(memory, 20 * gib, None, HEADROOM_BYTES, true, 8 * gib).unwrap(),
            45 * gib - HEADROOM_BYTES
        );
        let plentiful = MemorySnapshot {
            free: 120 * gib,
            ..memory
        };
        assert_eq!(
            limited_budget(plentiful, 0, None, HEADROOM_BYTES, true, 0).unwrap(),
            93 * gib - HEADROOM_BYTES
        );
    }

    #[test]
    fn history_limits_round_each_context_and_use_bound_page_table_offsets() {
        use crate::model::contract::{HistoryKind, PageTableView};
        let mut contract = crate::model::testing::metadata();
        contract.cache.page_tokens = 128;
        contract.cache.page_tables = vec![
            PageTableView {
                buffer: contract.graphs[0].inputs[0].buffer.clone(),
                page_offset: 2,
            },
            PageTableView {
                buffer: "unused-draft-table".into(),
                page_offset: 999,
            },
        ];
        // Cache storage semantics do not select a different sizing policy.
        for kind in [
            HistoryKind::PagedKeyValue,
            HistoryKind::PagedLatent,
            HistoryKind::SlidingWindow,
            HistoryKind::RecurrentState,
        ] {
            for region in &mut contract.cache.regions {
                region.kind = kind;
            }
            assert_eq!(
                page_ceiling(KvCacheLimit::Memory, false, 1025, 3, &contract).unwrap(),
                None
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Context, false, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 15
                })
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Concurrency, false, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 33
                })
            );
        }
        let mut overflow = contract.clone();
        overflow.cache.page_tokens = 1;
        assert!(page_ceiling(KvCacheLimit::Concurrency, false, u64::MAX, 64, &overflow).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, false, 0, 3, &contract).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, false, 1, 64, &contract).is_err());
    }

    fn core(row_bytes: u64, page_bytes: u64, maximum_pages: u64) -> Core {
        Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: [
                ("state", 0, row_bytes, 4096),
                ("kv", 1, page_bytes, maximum_pages),
            ]
            .into_iter()
            .map(|(name, capacity, unit_bytes, maximum)| Allocation {
                name: name.into(),
                nbytes: 0,
                alignment: 65536,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x200000000000),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity,
                    unit_bytes,
                    minimum: 0,
                    maximum,
                    pin_in_device: false,
                }),
            })
            .collect(),
        }
    }

    #[test]
    fn numeric_kv_counts_whole_logical_pages_across_requests_and_draft_storage() {
        let limit = |tokens: &str| page_ceiling_for_draft(tokens.parse().unwrap(), false, 4096, 3, 64, 2);
        assert_eq!(
            limit("262145").unwrap(),
            Some(PageLimit {
                minimum: 9,
                maximum: 4096
            })
        );
        assert_eq!(
            limit("576").unwrap(),
            Some(PageLimit {
                minimum: 9,
                maximum: 9
            })
        );
        assert!(limit("575").is_err());
    }

    #[test]
    fn prefix_pool_capture_shortfall_is_a_capacity_error_before_registration() {
        let cfg = crate::offload::PrefixCacheOffload {
            pool: Some(crate::offload::PoolOptions { address: "127.0.0.1:9001".into(), ca: None }),
            ..Default::default()
        };
        let geometry = [flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)];
        let layout = flare_selene::Layout::new(&geometry).unwrap();
        let pages = 128;
        let required = (pages + layout.row_slots() as u64) * layout.page_record_bytes;
        let plan = |budget| plan_prefix_cache_overhead(
            &cfg, &geometry, 1, 2, 0, 0, None, true, NonZeroU64::new(pages), pages, |_| Ok(budget),
        );
        assert!(matches!(plan(required - 1), Err(crate::Error::Execution(crate::ExecutionError::Capacity(_)))));
        assert!(plan(required).is_ok());
    }

    #[test]
    fn full_expert_residency_preserves_the_memory_mode_cache_allocation() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 8192)];
        let options = LoadOptions::default();
        let width = 64;
        let minimum = minimum_kv_pages(1, width, None).unwrap();
        let execution = row_backing_bytes(&cores[0], 2).unwrap();
        let pool_min = 216 * mib;
        let pool_max = 1024 * mib;
        let target = PageLimit {
            minimum,
            maximum: preferred_kv_tokens(&options, true).unwrap() / width,
        };
        let budget = execution + pool_max + (target.maximum + 128) * mib;
        let reserve = preferred_kv_reserve(
            &cores, &[budget - pool_min], 1, 1, width, target, |_, _| Some(0),
        ).unwrap()[0];
        let minimum_bytes = execution + minimum * mib;
        let pool = |preferred| size_device_pool_step(
            budget, minimum_bytes, preferred, 0, budget, pool_min, pool_max, mib, None,
        ).unwrap();
        assert_eq!(pool(minimum_bytes), pool_max);
        assert_eq!(pool(reserve), pool_max);
        let (_, pages, _) = capacities(
            &cores, &[budget - pool(reserve)], 1, 1, width, None, |_, _| Some(0),
        ).unwrap();
        assert_eq!(pages, target.maximum + 128);
        assert_eq!(preferred_kv_tokens(&options, false), None);
        let fixed_pool = LoadOptions { pool_vram_limit: Some("1G".parse().unwrap()), ..options };
        assert_eq!(preferred_kv_tokens(&fixed_pool, true), None);
    }

    #[test]
    fn optional_pool_growth_yields_to_attainable_kv_target() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 4096)];
        let execution = row_backing_bytes(&cores[0], 2).unwrap();
        let pool_min = 216 * mib;
        let minimum_kv = execution + mib;
        let target = PageLimit {
            minimum: 1,
            maximum: 2048,
        };
        for (available_pages, extra_pool, expected_pages) in [(2048, 300, 2048), (1200, 0, 1200)] {
            let budget = execution + pool_min + (available_pages + extra_pool) * mib;
            let reserve =
                preferred_kv_reserve(&cores, &[budget - pool_min], 1, 1, 64, target, |_, _| {
                    Some(0)
                })
                .unwrap()[0];
            let pool = size_device_pool_step(
                budget, minimum_kv, reserve, 0, budget, pool_min, budget, mib, None,
            )
            .unwrap();
            assert_eq!(pool, pool_min + extra_pool * mib);
            let (_, pages, _) =
                capacities(&cores, &[budget - pool], 1, 1, 64, Some(target), |_, _| {
                    Some(0)
                })
                .unwrap();
            assert_eq!(pages, expected_pages);
        }
        // Explicit negative VRAM limits use the original mandatory-cache budget.
        let budget = execution + 4096 * mib;
        let pool = size_device_pool_step(
            budget,
            minimum_kv,
            execution + 2048 * mib,
            0,
            budget,
            pool_min,
            budget,
            mib,
            Some("-512M".parse().unwrap()),
        )
        .unwrap();
        assert_eq!(pool, 2048 * mib);
    }

    #[test]
    fn preferred_kv_reserve_uses_shared_page_count_and_rank_specific_capture_costs() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 120), core(mib, 2 * mib, 500)];
        let growth = |rank: usize, pages: u64| Some((rank as u64 + 1) * pages * 4096);
        let rows = row_backing_bytes(&cores[0], 2).unwrap();
        let target = PageLimit {
            minimum: 1,
            maximum: 2048,
        };
        for pages in [37, 120] {
            let second_budget = rows + pages * 2 * mib + growth(1, pages).unwrap();
            let budgets = [1 << 30, second_budget];
            let reserves =
                preferred_kv_reserve(&cores, &budgets, 1, 1, 64, target, growth).unwrap();
            assert_eq!(
                reserves,
                [
                    rows + pages * mib + growth(0, pages).unwrap(),
                    second_budget
                ]
            );
        }
    }

    #[test]
    fn cache_geometry_orders_named_planes_independently_of_allocation_traversal() {
        let mut p = core(100 << 20, 2 << 20, 100000);
        p.allocations.push(Allocation {
            name: "kv-draft".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x300000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 1,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 100000,
                pin_in_device: false,
            }),
        });
        p.allocations.push(Allocation {
            name: "peer-0".into(),
            nbytes: 1 << 20,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x400000000000),
            memory: Memory::Peer,
            sizing: None,
        });
        let geometry = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry.page_tokens, 256);
        assert_eq!((geometry.row_capacity, geometry.page_capacity), (40, 5000));
        assert_eq!(geometry.row.name, "state");
        assert_eq!(geometry.row.unit_bytes, 100 << 20);
        assert_eq!(
            geometry
                .planes
                .iter()
                .map(|plane| (plane.name.as_str(), plane.unit_bytes))
                .collect::<Vec<_>>(),
            [("kv", 2 << 20), ("kv-draft", 4096)]
        );
        assert_eq!(geometry.planes[1].address, 0x300000000000);
        p.allocations.reverse();
        let reordered = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry, reordered);
        assert!(geometry.same_layout(&reordered));
        let original_ranks = vec![geometry.clone(); 4];
        let mut reordered_ranks = original_ranks.clone();
        reordered_ranks[3] = reordered;
        assert_eq!(
            flare_selene::geometry::fingerprint(&original_ranks),
            flare_selene::geometry::fingerprint(&reordered_ranks),
        );
        let mut options = core(4096, 4096, 16);
        assert_eq!(
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 8, 16, None).unwrap()
            ]),
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 80, 160, None).unwrap()
            ])
        );
        options.allocations.push(Allocation {
            name: "state-2".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x500000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 0,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 16,
                pin_in_device: false,
            }),
        });
        assert!(cache_geometry(&options, 64, 8, 16, None).is_err());
    }

    #[test]
    fn pool_registration_reduces_kv_supply_within_occupied_and_reserve_limits() {
        let gib = 1u64 << 30;
        let cores = [core(4096, 1 << 20, 65536)];
        let memory = MemorySnapshot {
            free: 20 * gib,
            total: 32 * gib,
        };
        for limit in [
            None,
            Some(MemoryLimit::Bytes(16 * gib)),
            Some(MemoryLimit::Reserve(4 * gib)),
            Some(MemoryLimit::Fraction(0.5)),
        ] {
            let available =
                limited_budget(memory, 4 * gib, limit, HEADROOM_BYTES, false, 0).unwrap();
            let before = capacities(&cores, &[available], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            let budget = crate::offload::pool::Budget {
                host: Ok(32 * gib),
                devices: vec![(available, false)],
            };
            let charges = budget.charges(32 * gib, (32 * gib) / 512);
            let after = capacities(&cores, &[available - charges[0]], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            assert!(after.1 < before.1);
            assert!(after.1 >= 8192 / 64);
        }
    }

    #[test]
    fn snapshot_capacity_grows_with_borrowable_kv_backing() {
        let cores = [core(65536, 65536, 100000)];
        let mut previous = 0;
        for budget in [64 << 20, 128 << 20, 512 << 20] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[budget], 4, 1, 64, None, |_, _| Some(0)).unwrap();
            assert_eq!(rows, 5 + snapshots);
            assert_eq!(snapshots, pages.min(4096 - 5));
            assert!(snapshots > previous.max(4 * 8));
            previous = snapshots;
        }
    }

    #[test]
    fn pool_capture_growth_charges_mapping_and_shared_host_memory_and_bounds_pages() {
        let layout = flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)]).unwrap();
        let reserved = 131 * 4096;
        assert_eq!(capture_growth(&layout, 130, reserved, 0, 1), Some(0));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 0), Some(8));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 2), Some(2056));
        assert_eq!(capture_growth(&layout, 132, reserved, 4096, 2), None);
        let cores = [core(4096, 4096, 1024)];
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None,
            |_, pages| capture_growth(&layout, pages, reserved, 4096, 1)).unwrap();
        assert_eq!(pages, 131);
    }

    #[test]
    fn pool_capture_growth_caps_at_max_sequence_pages_without_throttling_gpu_pages() {
        assert!(max_sequence_pages(NonZeroU64::new(1024).unwrap(), 0).is_err());
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1025).unwrap(), 64)
                .unwrap()
                .get(),
            17
        );
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1_048_576).unwrap(), 64)
                .unwrap()
                .get(),
            16_384
        );
        let layout =
            flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)])
                .unwrap();
        let max_pages = NonZeroU64::new(128).unwrap();
        let reserved = (max_pages.get() + layout.row_slots() as u64) * layout.page_record_bytes;
        assert_eq!(capture_growth(&layout, 512, reserved, 0, 1), None);
        assert_eq!(
            capture_growth(&layout, capture_chain_pages(512, max_pages), reserved, 0, 1),
            Some(0)
        );
        let cores = [core(4096, 4096, 1024)];
        let (_, uncapped_pages, _) =
            capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, pages| {
            capture_growth(&layout, capture_chain_pages(pages, max_pages), reserved, 0, 1)
        })
        .unwrap();
        assert_eq!(pages, uncapped_pages);
        assert!(pages > max_pages.get());
    }

    #[test]
    fn lower_concurrency_and_verification_move_physical_budget_to_kv() {
        let p = [core(100 << 20, 2 << 20, 100000)];
        let budget = [80 << 30];
        let full = capacities(&p, &budget, 32, 6, 64, None, |_, _| Some(0)).unwrap();
        let reduced = capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap();
        let target_only = capacities(&p, &budget, 4, 1, 64, None, |_, _| Some(0)).unwrap();
        assert!(full.0 - full.2 > reduced.0 - reduced.2);
        assert!(reduced.0 - reduced.2 > target_only.0 - target_only.2);
        assert!(full.1 < reduced.1 && reduced.1 < target_only.1);
        assert_eq!(reduced.0, 1 + 4 * 6 + reduced.2);
        for (rows, pages, snapshots) in [full, reduced, target_only] {
            let used =
                row_backing_bytes(&p[0], rows - snapshots).unwrap() + bytes(&p[0], 1, pages).unwrap();
            assert!(used <= budget[0] && budget[0] - used < 2 << 20);
        }
        // Capture concurrency is deliberately absent from the allocation policy.
        assert_eq!(reduced, capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap());
    }

    #[test]
    fn ranks_share_capacities_and_respect_alignment_and_virtual_extents() {
        let p = [core(123456, 45678, 1000), core(246912, 91356, 1000)];
        let (rows, pages, snapshots) =
            capacities(&p, &[256 << 20, 80 << 20], 4, 3, 256, None, |_, _| Some(0)).unwrap();
        assert!(pages <= 1000);
        for (p, budget) in p.iter().zip([256 << 20, 80 << 20]) {
            assert!(
                row_backing_bytes(p, rows - snapshots).unwrap() + bytes(p, 1, pages).unwrap()
                    <= budget
            );
        }
        assert!(capacities(&p, &[256 << 20, 1 << 20], 4, 3, 256, None, |_, _| Some(0)).is_err());
        let (_, pages, _) =
            capacities(&[core(1024, 1024, 1024)], &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        assert_eq!(pages, 1024);
    }

    #[test]
    fn sentinel_row_savings_increase_kv_page_capacity() {
        let align = 2 << 20;
        let row_bytes = 82_143_488;
        let page_bytes = 3_481_600;
        let mut p = core(row_bytes, page_bytes, 2048);
        for a in &mut p.allocations {
            a.alignment = align as usize;
        }
        // Without sentinel aliasing, 2 rows need 158 MiB; with aliasing, 82 MiB (-76 MiB).
        assert_eq!(bytes(&p, 0, 2).unwrap(), 158 << 20);
        assert_eq!(row_backing_bytes(&p, 2).unwrap(), 82 << 20);
        let budget = 900 << 20;
        let (_, pages, _) =
            capacities(&[p], &[budget], 1, 1, 128, None, |_, _| Some(0)).unwrap();
        let expected = (budget - (82 << 20)) / page_bytes;
        assert!(
            pages >= expected - 1 && pages <= expected,
            "pages={pages}, expected≈{expected}"
        );
    }

    #[test]
    fn capped_pools_can_shrink_below_the_default_floor_without_exceeding_the_ceiling() {
        let cores = [
            core(65536, 1 << 20, 10000),
            core(65536, 2 << 20, 10000),
        ];
        let limit = Some(PageLimit {
            minimum: 4,
            maximum: 16,
        });
        for width in [1, 6] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[1 << 30, 1 << 30], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert_eq!(pages, 16);
            assert_eq!(rows - snapshots, 1 + 4 * width);
            // A busy TP rank reduces the common pool. Context mode still starts with fewer
            // pages than a full context when the usable memory budget requires it.
            let (_, pages, _) =
                capacities(&cores, &[1 << 30, 20 << 20], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert!((4..16).contains(&pages));
        }
        assert!(capacities(&cores, &[1 << 30, 1 << 20], 4, 6, 64, limit, |_, _| Some(0)).is_err());
        assert!(capacities(&cores, &[1 << 30, 20 << 20], 4, 6, 64, None, |_, _| Some(0)).is_err());
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_memory_limits_account_for_context_and_allocations() {
        use super::super::driver::Driver;
        let driver = Driver::load().unwrap();
        unsafe {
            let initial = NativeResources::memory_before_context(0).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut p = core(65536, 65536, 1024);
            for (value, attribute) in p.architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            p.allocations.truncate(1);
            p.allocations[0].sizing = None;
            p.allocations[0].address = None;
            p.allocations[0].nbytes = 8 << 20;
            let mut owner = NativeResources::initialize(&p, 0).unwrap();
            let phase = StartupProgress::silent().phase("Test memory", None);
            owner.allocate(&p, &phase).unwrap();
            let memory = owner.memory_snapshot().unwrap();
            assert_eq!(memory.total, initial.total);
            let loaded = fixed_bytes(&p, owner.integrated)
                .unwrap()
                .max(initial.free.saturating_sub(memory.free));
            assert!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(loaded.saturating_sub(1))),
                    0,
                    owner.integrated,
                    0
                )
                .is_err()
            );
            let cap = loaded + (16 << 20);
            assert_eq!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(cap)),
                    0,
                    owner.integrated,
                    0
                )
                .unwrap(),
                16 << 20
            );
        }
    }

    #[test]
    fn planned_host_future_counts_input_window_once() {
        let tier_host = 256u64 << 20;
        let input_window = 64u64 << 20;
        let index_headroom = flare_selene::input::INDEX_HEADROOM_BYTES;
        let restore_host = 32u64 << 20;
        let source_window = 16u64 << 20;
        let offload_host = tier_host + index_headroom + restore_host;
        assert_eq!(
            planned_host_future(offload_host, input_window, source_window).unwrap(),
            tier_host + index_headroom + restore_host + input_window + source_window
        );
        assert_eq!(
            planned_host_future(0, input_window, source_window).unwrap(),
            input_window + source_window
        );
    }

    #[test]
    fn cache_geometry_ignores_device_pool_and_resizes_2d_pool_buffer() {
        let mut p = core(65536, 32768, 1024);
        p.allocations.push(Allocation {
            name: "runtime_device_pool".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 0,
                maximum: 24576,
                pin_in_device: false,
            }),
        });
        let geom = cache_geometry(&p, 64, 16, 1024, None).unwrap();
        assert!(
            geom.planes.iter().all(|pl| pl.name != "runtime_device_pool"),
            "DEVICE_POOL allocation must not be included in KV cache planes"
        );
        assert_eq!(geom.planes.len(), 1);

        let mut buf_2d = super::super::protobuf::wire::Buffer {
            name: "runtime_device_pool".into(),
            nbytes: 128 * 2_764_800,
            dtype: "uint8".into(),
            shape: vec![128, 2_764_800],
            strides: vec![2_764_800, 1],
            reference: None,
        };
        let agreed = 12u64 << 30;
        resize_device_pool_buffer(&mut buf_2d, agreed);
        let expected_slots = agreed / 2_764_800;
        assert_eq!(buf_2d.shape, vec![expected_slots, 2_764_800]);
        assert_eq!(buf_2d.nbytes, expected_slots * 2_764_800);

        let mut buf_1d = super::super::protobuf::wire::Buffer {
            name: "flat_pool".into(),
            nbytes: 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            strides: vec![1],
            reference: None,
        };
        resize_device_pool_buffer(&mut buf_1d, 64 << 20);
        assert_eq!(buf_1d.shape, vec![64 << 20]);
        assert_eq!(buf_1d.nbytes, 64 << 20);
    }

    #[test]
    fn async_transfer_device_reserve_accounts_for_pinned_host_page_tables() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let bounce =
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(4096, u64::MAX);
        let mut p = core(65536, 32768, 1024);

        // No async transfer channels -> zero device reserve and zero host cap.
        assert_eq!(
            async_transfer_device_reserve(&p, 256 * gib, 512 * gib, 1, None, false),
            AsyncTransferBudget {
                device_reserve: 0,
                host_reserve: 0,
                host_cap: 0,
            }
        );

        let channel = |name: &str, max_host: u64, alignment: u32| AsyncTransfer {
            name: name.into(),
            device_pool: "pool".into(),
            completion_slots: 64,
            ring_capacity: 64,
            alignment,
            max_host_pool_bytes: max_host,
            ..Default::default()
        };
        p.execution = Some(Execution {
            async_transfers: vec![channel("extents", 160 * gib, 4096)],
            ..Default::default()
        });

        // 160 GiB pinned host pool consumes 320 MiB of GPU MMU page tables plus bounce + base margin.
        let b160 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(160 * gib))),
            false,
        );
        assert_eq!(b160.host_cap, 160 * gib);
        assert_eq!(b160.host_reserve, 160 * gib + bounce);
        assert_eq!(
            b160.device_reserve,
            (160 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        assert!(b160.device_reserve > 576 * mib);

        // Zero host pool still reserves bounce-pool page tables plus base stream margin.
        let b0 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b0.host_cap, 0);
        assert_eq!(b0.host_reserve, bounce);
        assert_eq!(
            b0.device_reserve,
            bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Negative RAM reserve leaves the full reserve free after accounting for bounce staging.
        let bres = async_transfer_device_reserve(
            &p,
            100 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(20 * gib))),
            false,
        );
        assert_eq!(bres.host_cap, 80 * gib - bounce);
        assert_eq!(bres.host_reserve, 80 * gib);
        assert_eq!(
            bres.device_reserve,
            (80 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Per-host limits divide across local discrete ranks after applying the host-wide limit
        // or reserve, and multi-rank UVA charges page tables for the aggregate host-pinned bytes.
        let b_tp8_res = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(8 * gib))),
            false,
        );
        assert_eq!(b_tp8_res.host_cap, (224 * gib - 8 * bounce - 8 * gib) / 8);
        assert_eq!(b_tp8_res.host_reserve * 8, 216 * gib);
        assert_eq!(
            b_tp8_res.device_reserve,
            (216 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        let b_tp8_abs = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(64 * gib))),
            false,
        );
        assert_eq!(b_tp8_abs.host_cap, 8 * gib);
        assert_eq!(b_tp8_abs.host_reserve, 8 * gib + bounce);
        assert_eq!(
            b_tp8_abs.device_reserve,
            ((8 * gib + bounce) * 8).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Large alignment (> 32 MiB) disables bounce staging, so reserve charges zero bounce bytes.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 64 << 20;
        let b_align = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b_align.device_reserve, ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
        assert_eq!(b_align.host_reserve, 0);

        // Large host (512 GiB channel on 1 TiB host) scales GPU page-table reserve linearly
        // and leaves bounce-pool headroom in host RAM.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 4096;
        p.execution.as_mut().unwrap().async_transfers[0].max_host_pool_bytes = 512 * gib;
        let b512 = async_transfer_device_reserve(&p, 700 * gib, 1024 * gib, 1, None, false);
        assert_eq!(b512.host_cap, 700 * gib - bounce);
        assert_eq!(b512.host_reserve, 512 * gib + bounce);
        assert_eq!(
            b512.device_reserve,
            (512 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Discrete GPU with tight host RAM reserves bounce pool first so host_pool + bounce <= avail.
        let b_tight = async_transfer_device_reserve(&p, 2 * gib, 64 * gib, 1, None, false);
        assert!(b_tight.host_reserve <= 2 * gib);
        assert_eq!(b_tight.host_cap, 2 * gib - bounce);

        // Host with < 16 GiB total RAM caps bounce reserve to 64 MiB instead of 512 MiB.
        let low_bounce = crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES;
        let b_low_ram = async_transfer_device_reserve(
            &p,
            4 * gib,
            8 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b_low_ram.host_cap, 0);
        assert_eq!(b_low_ram.host_reserve, low_bounce);
        assert_eq!(
            b_low_ram.device_reserve,
            low_bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
    }

    #[test]
    fn integrated_async_transfer_deducts_full_unified_dram_and_avoids_double_spend() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let bounce =
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(4096, u64::MAX);
        let mut p = core(65536, 32768, 1024);
        p.execution = Some(Execution {
            async_transfers: vec![AsyncTransfer {
                name: "experts".into(),
                device_pool: "pool".into(),
                completion_slots: 64,
                ring_capacity: 64,
                alignment: 4096,
                max_host_pool_bytes: 160 * gib,
                ..Default::default()
            }],
            ..Default::default()
        });

        // On GB10/Jetson (integrated == true) with no explicit --pool-ram, HOST_POOL
        // defaults to 0 so unified DRAM goes to direct DEVICE_POOL + KV cache, while full bounce
        // pool + page tables + stream margin is deducted from unified DRAM.
        let avail_above_kv = 76 * gib;
        let default_gb10 =
            async_transfer_device_reserve(&p, avail_above_kv, 128 * gib, 1, None, true);
        assert_eq!(default_gb10.host_cap, 0);
        let expected_bounce_only =
            bounce + bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(default_gb10.device_reserve, expected_bounce_only);
        assert_eq!(default_gb10.host_reserve, expected_bounce_only);

        // Explicit --pool-ram 16G deducts full 16 GiB + bounce + page tables + margin
        // from unified DRAM so DEVICE_POOL + HOST_POOL + bounce + KV cannot exceed physical DRAM.
        let explicit_16g = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(16 * gib))),
            true,
        );
        assert_eq!(explicit_16g.host_cap, 16 * gib);
        let expected_16g = 16 * gib
            + bounce
            + (16 * gib + bounce).div_ceil(512)
            + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(explicit_16g.device_reserve, expected_16g);
        assert_eq!(explicit_16g.host_reserve, expected_16g);
        assert!(explicit_16g.device_reserve <= avail_above_kv);

        // Oversized explicit --pool-ram 100G clamps so unified DRAM reserve never eats
        // into min_kv_reserve.
        let oversized = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * gib))),
            true,
        );
        assert!(
            oversized.device_reserve <= avail_above_kv,
            "integrated reserve {} exceeded headroom above min_kv {}",
            oversized.device_reserve,
            avail_above_kv
        );

        // 8 GiB integrated host caps bounce reserve to 64 MiB.
        let low_bounce = crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES;
        let low_integrated = async_transfer_device_reserve(&p, 4 * gib, 8 * gib, 1, None, true);
        assert_eq!(low_integrated.host_cap, 0);
        let expected_low =
            low_bounce + low_bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(low_integrated.device_reserve, expected_low);
        assert_eq!(low_integrated.host_reserve, expected_low);
        assert!(oversized.host_cap > 70 * gib);
    }

    #[test]
    fn bounce_pool_reservation_and_worker_allocation_share_host_ram_threshold() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let alignment = 4096u32;

        // Live OS/cgroup host RAM queried by memory.rs and worker.rs must be identical.
        let worker_total = crate::async_transfer::worker::total_host_ram_bytes();
        let (_, memory_total) = async_transfer_host_ram(0, false);
        assert_eq!(
            memory_total, worker_total,
            "memory.rs and worker.rs must observe the exact same host RAM total"
        );
        assert!(worker_total > 0);

        // Across the 16 GiB boundary (below, at, and above) both integrated reservation and
        // worker allocation must agree on the bounce pool ceiling, and allocated bounce bytes
        // must never exceed the reserved ceiling.
        let low_ram = 16 * gib - 4096;
        let at_threshold = 16 * gib;
        let high_ram = 64 * gib;
        for (total_ram, expected_cap) in [
            (low_ram, crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES),
            (at_threshold, crate::async_transfer::worker::MAX_BOUNCE_POOL_BYTES),
            (high_ram, crate::async_transfer::worker::MAX_BOUNCE_POOL_BYTES),
            (worker_total, crate::async_transfer::worker::effective_max_bounce_pool_bytes(worker_total)),
        ] {
            let reserved_bounce =
                crate::async_transfer::worker::max_bounce_pool_bytes_for_host(alignment, total_ram);
            assert_eq!(reserved_bounce, expected_cap);
            let integrated_budget = async_transfer_device_reserve_from_specs(
                &[(alignment, 64 * gib)],
                total_ram / 2,
                total_ram,
                1,
                None,
                true,
            );
            let expected_reserve = reserved_bounce
                + reserved_bounce.div_ceil(512)
                + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
            assert_eq!(integrated_budget.device_reserve, expected_reserve);
            for extent_bytes in [1 * mib, 8 * mib, 16 * mib, 32 * mib, 48 * mib] {
                let (slots, slot_bytes) =
                    crate::async_transfer::worker::bounce_pool_geometry_for_host(
                        extent_bytes,
                        alignment,
                        total_ram,
                    );
                assert!(
                    (slots as u64) * slot_bytes <= reserved_bounce,
                    "worker bounce pool {} exceeds reserved {} at total_ram={total_ram}",
                    (slots as u64) * slot_bytes,
                    reserved_bounce
                );
            }
        }
    }

    #[test]
    fn validate_agreed_device_pools_enforces_bounds_count_and_alignment() {
        let align = 2u64 << 20;
        validate_agreed_device_pools(
            &[32 << 20, 0],
            &[64 << 20, 16 << 20],
            &[16 << 20, 0],
            &[align, align],
        )
        .unwrap();
        // Below required minimum fails.
        assert!(
            validate_agreed_device_pools(&[8 << 20], &[64 << 20], &[16 << 20], &[align])
                .unwrap_err()
                .to_string()
                .contains("below its required minimum")
        );
        // Exceeding local proposal fails.
        assert!(
            validate_agreed_device_pools(&[80 << 20], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("cannot back")
        );
        // Misaligned size fails.
        assert!(
            validate_agreed_device_pools(&[(32 << 20) + 4096], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("unaligned")
        );
        // Length mismatch fails.
        assert!(
            validate_agreed_device_pools(
                &[32 << 20],
                &[64 << 20, 16 << 20],
                &[0, 0],
                &[align, align],
            )
            .unwrap_err()
            .to_string()
            .contains("different number")
        );
    }

    #[test]
    fn linux_meminfo_parses_valid_and_rejects_missing_or_malformed() {
        let valid = "MemTotal:       131072000 kB
MemFree:          2097152 kB
MemAvailable:    98566144 kB
Buffers:           524288 kB
Cached:          94371840 kB
SwapTotal:              0 kB
";
        assert_eq!(
            LinuxMemInfo::parse(valid),
            Some(LinuxMemInfo {
                free: 2 << 30,
                available: 94 << 30,
                cached: 90 << 30,
            })
        );

        let zeros = "MemFree: 0 kB\nMemAvailable: 0 kB\nCached: 0 kB\n";
        assert_eq!(
            LinuxMemInfo::parse(zeros),
            Some(LinuxMemInfo {
                free: 0,
                available: 0,
                cached: 0,
            })
        );

        for invalid in [
            "",
            "MemFree: 1024 kB\nMemAvailable: 2048 kB\n",
            "MemFree: 1024 kB\nCached: 2048 kB\n",
            "MemAvailable: 1024 kB\nCached: 2048 kB\n",
            "MemFree: -1 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 MB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 kB extra\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 18446744073709551615 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: abc kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
        ] {
            assert_eq!(LinuxMemInfo::parse(invalid), None, "input={invalid:?}");
        }
    }

    #[test]
    fn integrated_plan_cache_summary_and_page_cache_warning() {
        let polluted = LinuxMemInfo {
            free: 2 << 30,
            available: (12 << 30) + (1 << 20),
            cached: 11 << 30,
        };
        let mut summary = "per GPU: 50.00 GiB loaded · 40.00 GiB cache budget".to_owned();
        let warning = append_integrated_meminfo(&mut summary, polluted, true)
            .expect("expected warning when reclaimable gap exceeds 10 GiB and memory-limited");
        assert!(
            summary.contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{summary}"
        );
        assert!(
            warning.contains("reclaimable Linux page cache"),
            "{warning}"
        );
        assert!(warning.contains("10.00 GiB"), "{warning}");
        assert!(
            !warning.contains("MemFree 2.00 GiB"),
            "warning should not duplicate the MemInfo triple already printed in Plan cache: {warning}"
        );

        // Not memory-limited -> still appends summary, no warning.
        let mut uncapped_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut uncapped_summary, polluted, false),
            None
        );
        assert!(
            uncapped_summary
                .contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{uncapped_summary}"
        );

        // Exactly 10 GiB reclaimable gap does not cross the >10 GiB threshold.
        let at_threshold = LinuxMemInfo {
            free: 2 << 30,
            available: 12 << 30,
            cached: 10 << 30,
        };
        let mut threshold_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut threshold_summary, at_threshold, true),
            None
        );
    }

    #[test]
    fn integrated_ctx_oom_enrichment_and_drop_caches_hint() {
        let oom = |op: &str| {
            crate::Error::Execution(crate::ExecutionError::Driver(crate::CudaError {
                operation: op.into(),
                code: super::super::driver::CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };
        let polluted = LinuxMemInfo {
            free: 1 << 30,
            available: 16 << 30,
            cached: 14 << 30,
        };

        for op in ["cuCtxCreate_v2", "cuDevicePrimaryCtxRetain"] {
            let enriched = enrich_integrated_ctx_oom(oom(op), Some(polluted));
            assert!(matches!(
                &enriched,
                crate::Error::Execution(crate::ExecutionError::Driver(cuda))
                    if cuda.code == super::super::driver::CUDA_ERROR_OUT_OF_MEMORY
            ));
            let text = enriched.to_string();
            assert!(text.contains(op), "{text}");
            assert!(
                text.contains("MemFree 1.00 GiB / MemAvailable 16.00 GiB / Cached 14.00 GiB"),
                "{text}"
            );
            assert!(text.contains("drop_caches"), "{text}");
        }

        // Gap <= 4 GiB attaches meminfo without the drop_caches hint.
        let clean = LinuxMemInfo {
            free: 4 << 30,
            available: 8 << 30,
            cached: 3 << 30,
        };
        let enriched_clean = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), Some(clean));
        let clean_text = enriched_clean.to_string();
        assert!(
            clean_text.contains("MemFree 4.00 GiB / MemAvailable 8.00 GiB / Cached 3.00 GiB"),
            "{clean_text}"
        );
        assert!(!clean_text.contains("drop_caches"), "{clean_text}");

        // Missing meminfo (including discrete GPU / non-OOM caller paths) leaves the error unchanged.
        let no_info = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), None);
        assert!(!no_info.to_string().contains("MemFree"), "{no_info}");
    }

    #[test]
    fn deferred_engram_row_cache_policy_and_integrated_budget_equivalence() {
        let defer = |has_tables, integrated, storage, cache_bytes| {
            super::super::policy::resolve_auto_embedding_plan(
                super::super::policy::EmbeddingProfile {
                    has_tables,
                    ..Default::default()
                },
                0,
                integrated,
                Some(storage),
                Some(cache_bytes),
                None,
                false,
            )
            .defer_row_cache
        };
        assert!(defer(true, true, crate::engram::Storage::Disk, 22 << 30));
        assert!(!defer(false, true, crate::engram::Storage::Disk, 22 << 30));
        assert!(!defer(true, false, crate::engram::Storage::Disk, 22 << 30));
        assert!(!defer(true, true, crate::engram::Storage::Ram, 22 << 30));
        assert!(!defer(true, true, crate::engram::Storage::Disk, 0));

        let mut options = LoadOptions::default();
        options.embedding_table_storage = Some(crate::engram::Storage::Disk);
        options.embedding_table_resident_scales = Some(true);
        options.embedding_table_cache_bytes = Some(22 << 30);
        let plan = plan_engram_host_memory_with_budget(
            true,
            true,
            31 << 30,
            2 << 30,
            0,
            128 << 20,
            16 << 20,
            true,
            None,
            &options,
        )
        .unwrap();
        let immediate = plan.host_memory(false);
        let deferred = plan.host_memory(true);
        assert_eq!(immediate.loaded, plan.total_bytes);
        assert_eq!(immediate.deferred, 0);
        assert_eq!(deferred.loaded, 2 << 30);
        assert_eq!(deferred.deferred, (22 << 30) + (128 << 20) + (16 << 20));
        assert_eq!(deferred.total(), immediate.total());

        // Compare immediate vs deferred accounting across every MemoryLimit variant and
        // both driver-overhead (> fixed) and external-reclaim (< fixed) observed drops.
        let total = 120u64 << 30;
        let cores_fixed = 74u64 << 30;
        let other_future = 1u64 << 30;
        let reserve = 128u64 << 20;
        let free_after_all = 17u64 << 30;
        let free_before_deferred = free_after_all + deferred.deferred;

        for base_drop in [cores_fixed + (2 << 30), cores_fixed - (2 << 30)] {
            let (imm_loaded, imm_future) = integrated_cache_accounting(
                cores_fixed,
                base_drop + immediate.loaded,
                other_future,
                immediate,
            )
            .unwrap();
            let (def_loaded, def_future) = integrated_cache_accounting(
                cores_fixed,
                base_drop + deferred.loaded,
                other_future,
                deferred,
            )
            .unwrap();
            assert_eq!(imm_loaded + imm_future, def_loaded + def_future);

            let imm_mem = MemorySnapshot {
                free: free_after_all,
                total,
            };
            let def_mem = MemorySnapshot {
                free: free_before_deferred,
                total,
            };
            for limit in [
                None,
                Some(MemoryLimit::Reserve(6 << 30)),
                Some(MemoryLimit::Bytes(108 << 30)),
                Some(MemoryLimit::Bytes(90 << 30)),
                Some(MemoryLimit::Fraction(0.9)),
            ] {
                let imm_kv =
                    limited_budget(imm_mem, imm_loaded, limit, reserve, true, imm_future);
                let def_kv =
                    limited_budget(def_mem, def_loaded, limit, reserve, true, def_future);
                assert_eq!(
                    imm_kv.is_ok(),
                    def_kv.is_ok(),
                    "limit={limit:?} base_drop={base_drop}"
                );
                if let (Ok(a), Ok(b)) = (imm_kv, def_kv) {
                    assert_eq!(a, b, "KV budget mismatch for limit={limit:?}");
                }
                let imm_offload =
                    integrated_offload_host_budget(imm_mem, imm_loaded, limit, other_future);
                let def_offload = integrated_offload_host_budget(
                    def_mem,
                    def_loaded,
                    limit,
                    other_future + deferred.deferred,
                );
                assert_eq!(
                    imm_offload, def_offload,
                    "offload host budget mismatch for limit={limit:?}"
                );
            }
        }
    }

    #[test]
    fn disk_engram_defaults_all_fit_cap_and_refinement() {
        use crate::engram::{Index, Plane, Planes, Storage, Table};

        // 1. Default Disk LoadOptions settings on discrete and integrated GPUs.
        let mut opts = LoadOptions::default();
        opts.embedding_table_storage = Some(Storage::Disk);
        assert!(opts.embedding_resident_scales(true, false));
        assert!(!opts.embedding_resident_scales(true, true));
        assert_eq!(opts.embedding_cache_bytes(true, false), 4 << 30);
        assert_eq!(opts.embedding_cache_bytes(true, true), 1 << 30);
        assert!(opts.embedding_prefetch(1 << 30));
        assert!(!opts.embedding_prefetch(0));

        // 2. plan_engram_host_memory_with_budget caps unused cache & prefetch when all tables fit.
        let mut fit_opts = LoadOptions::default();
        fit_opts.embedding_table_storage = Some(Storage::Disk);
        fit_opts.embedding_table_resident_scales = Some(true);
        fit_opts.embedding_table_cache_bytes = Some(24 << 30);
        let all_fit = plan_engram_host_memory_with_budget(
            true,
            true,
            10 << 30,
            1 << 30,
            0,
            64 << 20,
            8 << 20,
            true,
            None,
            &fit_opts,
        )
        .unwrap();
        assert_eq!(all_fit.resident_bytes, 11 << 30);
        assert_eq!(all_fit.cache_bytes, 0);
        assert!(!all_fit.prefetch_enabled);
        assert_eq!(all_fit.prefetch_queue_bytes, 0);
        assert_eq!(all_fit.total_bytes, (11 << 30) + (64 << 20));

        // 3. refine_engram_plan: 0-table promotion, partial promotion, resident_scales=true/false,
        //    all-promoted zeroing, prefetch queue exclusion for promoted tables, and multi-group split.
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
            prefetch: Some((format!("p{layer}"), 64)),
        };
        let group = (
            Index {
                tables: vec![
                    make_table(14, 200 << 20, 10 << 20),
                    make_table(1, 100 << 20, 5 << 20),
                ],
            },
            vec![0usize],
        );

        // Partial promotion with resident_scales=true: only weight plane counts against budget.
        let mut p_opts = LoadOptions::default();
        p_opts.embedding_table_storage = Some(Storage::Disk);
        p_opts.embedding_table_resident_scales = Some(true);
        p_opts.embedding_table_cache_bytes = Some(150 << 20);
        let base = plan_engram_host_memory_with_budget(
            true,
            true,
            300 << 20,
            15 << 20,
            0,
            4 << 20,
            2 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        let (refined, planned) =
            refine_engram_plan(base, std::slice::from_ref(&group), &[64], true, &p_opts).unwrap();
        assert_eq!(
            (
                planned.promotion.resident_tables,
                planned.promotion.total_tables
            ),
            (1, 2)
        );
        assert_eq!(planned.promotion.next_promotion_bytes, Some(300 << 20));
        assert_eq!(planned.promotion.all_tables_ram_bytes, 300 << 20);
        assert!(!planned.group_plans[0][0].resident);
        assert!(planned.group_plans[0][1].resident);
        assert_eq!(refined.resident_bytes, (100 + 5 + 10) << 20);
        assert_eq!(refined.cache_bytes, 50 << 20);
        assert!(refined.prefetch_enabled);
        assert_eq!(refined.prefetch_queue_bytes, 64 * 8);

        // Sub-minimum post-promotion leftover (1024 B over L1 weights) must clamp L14 to uncached
        // disk (`cache_bytes == 0`, `prefetch_enabled == false`, `prefetch_queue_bytes == 0`).
        p_opts.embedding_table_cache_bytes = Some((100 << 20) + 1024);
        let base_tiny_left = plan_engram_host_memory_with_budget(
            true,
            true,
            300 << 20,
            15 << 20,
            0,
            4 << 20,
            2 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        let (refined_clamped, planned_c) = refine_engram_plan(
            base_tiny_left,
            std::slice::from_ref(&group),
            &[64],
            true,
            &p_opts,
        )
        .unwrap();
        assert_eq!(
            (
                planned_c.promotion.resident_tables,
                planned_c.promotion.total_tables
            ),
            (1, 2)
        );
        assert!(planned_c.group_plans[0][1].resident);
        assert!(!planned_c.group_plans[0][0].resident);
        assert_eq!(planned_c.group_plans[0][0].cache_bytes, 0);
        assert_eq!(refined_clamped.resident_bytes, (100 + 5 + 10) << 20);
        assert_eq!(refined_clamped.cache_bytes, 0);
        assert!(!refined_clamped.prefetch_enabled);
        assert_eq!(refined_clamped.prefetch_queue_bytes, 0);

        // Partial budget with resident_scales=false: weight + scale count against budget, so 102 MiB
        // promotes 0 tables (L1 needs 105 MiB) and stays pure disk row cache.
        p_opts.embedding_table_resident_scales = Some(false);
        p_opts.embedding_table_cache_bytes = Some(102 << 20);
        let base_no_rs = plan_engram_host_memory_with_budget(
            true,
            true,
            300 << 20,
            15 << 20,
            0,
            4 << 20,
            2 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        let (refined_no_rs, planned_no_rs) = refine_engram_plan(
            base_no_rs,
            std::slice::from_ref(&group),
            &[64],
            true,
            &p_opts,
        )
        .unwrap();
        assert_eq!(planned_no_rs.promotion.resident_tables, 0);
        assert_eq!(planned_no_rs.promotion.next_promotion_bytes, Some(105 << 20));
        assert_eq!(planned_no_rs.promotion.all_tables_ram_bytes, 315 << 20);
        assert_eq!(refined_no_rs.resident_bytes, 0);
        assert_eq!(refined_no_rs.cache_bytes, 102 << 20);

        // Symmetric 2-group TP layout: partial budget (250 MiB) promotes L1 atomically on BOTH
        // ranks (200 MiB total, zero TP stragglers) and splits leftover 50 MiB across L14 shards.
        p_opts.embedding_table_resident_scales = Some(true);
        p_opts.embedding_table_cache_bytes = Some(250 << 20);
        let base_2g_partial = plan_engram_host_memory_with_budget(
            true,
            true,
            600 << 20,
            30 << 20,
            0,
            8 << 20,
            4 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        let groups = vec![group.clone(), group];
        let (refined_2g_partial, planned_2gp) =
            refine_engram_plan(base_2g_partial, &groups, &[64, 64], true, &p_opts).unwrap();
        assert_eq!(
            (
                planned_2gp.promotion.resident_tables,
                planned_2gp.promotion.total_tables
            ),
            (2, 4)
        );
        assert_eq!(planned_2gp.promotion.next_promotion_bytes, Some(600 << 20));
        assert_eq!(planned_2gp.promotion.all_tables_ram_bytes, 600 << 20);
        assert!(planned_2gp.group_plans[0][1].resident && planned_2gp.group_plans[1][1].resident);
        assert!(
            !planned_2gp.group_plans[0][0].resident && !planned_2gp.group_plans[1][0].resident
        );
        assert_eq!(planned_2gp.group_plans[0][0].cache_bytes, 25 << 20);
        assert_eq!(planned_2gp.group_plans[1][0].cache_bytes, 25 << 20);
        assert_eq!(refined_2g_partial.resident_bytes, (200 + 30) << 20);
        assert_eq!(refined_2g_partial.cache_bytes, 50 << 20);
        assert!(refined_2g_partial.prefetch_enabled);
        assert_eq!(refined_2g_partial.prefetch_queue_bytes, 2 * 64 * 8);

        // All-promoted across 2 groups zeroes disk cache & prefetch.
        p_opts.embedding_table_cache_bytes = Some(700 << 20);
        let base_2g = plan_engram_host_memory_with_budget(
            true,
            true,
            600 << 20,
            30 << 20,
            0,
            8 << 20,
            4 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        let (refined_2g, planned_2g) =
            refine_engram_plan(base_2g, &groups, &[64, 64], true, &p_opts).unwrap();
        assert_eq!(
            (
                planned_2g.promotion.resident_tables,
                planned_2g.promotion.total_tables
            ),
            (4, 4)
        );
        assert_eq!(planned_2g.promotion.next_promotion_bytes, None);
        assert_eq!(refined_2g.resident_bytes, 630 << 20);
        assert_eq!(refined_2g.cache_bytes, 0);
        assert!(!refined_2g.prefetch_enabled);
        assert_eq!(refined_2g.prefetch_queue_bytes, 0);

        // Asymmetric multi-group case where aggregate budget == aggregate weights:
        // global atomic promotion strands zero surplus and agrees identically with
        // `plan_engram_host_memory_with_budget`'s `all_tables_fit` estimate.
        let small_group = (
            Index {
                tables: vec![make_table(1, 100 << 20, 5 << 20)],
            },
            vec![0usize],
        );
        let large_group = (
            Index {
                tables: vec![make_table(14, 300 << 20, 15 << 20)],
            },
            vec![1usize],
        );
        p_opts.embedding_table_resident_scales = Some(true);
        p_opts.embedding_table_cache_bytes = Some(400 << 20);
        let base_asym = plan_engram_host_memory_with_budget(
            true,
            true,
            400 << 20,
            20 << 20,
            0,
            8 << 20,
            2 * 64 * 8,
            true,
            None,
            &p_opts,
        )
        .unwrap();
        assert!(!base_asym.prefetch_enabled);
        let asym_groups = vec![small_group, large_group];
        let (refined_asym, planned_asym) =
            refine_engram_plan(base_asym, &asym_groups, &[64, 64], true, &p_opts).unwrap();
        assert_eq!(
            (
                planned_asym.promotion.resident_tables,
                planned_asym.promotion.total_tables
            ),
            (2, 2)
        );
        assert_eq!(planned_asym.promotion.next_promotion_bytes, None);
        assert_eq!(refined_asym, base_asym);

        // 4. Auto-Disk whole-table promotion caps leftover disk RowCache to default_cap (4 GiB
        //    discrete / 1 GiB unified), computes logical-group promotion size across sharded TP
        //    groups, and caps RowCache when zero tables promote.
        let gib = 1usize << 30;
        let auto_group = (
            Index {
                tables: vec![
                    make_table(1, 10 * gib, 128 << 20),
                    make_table(14, 120 * gib, 512 << 20),
                ],
            },
            vec![0usize],
        );
        let auto_opts = LoadOptions::default();
        let smallest_disc = crate::engram::smallest_logical_table_promo_bytes(
            std::slice::from_ref(&auto_group),
            true,
        )
        .unwrap();
        assert_eq!(smallest_disc, 10 << 30);
        let base_disc = plan_engram_host_memory_with_budget(
            true,
            true,
            130 << 30,
            640 << 20,
            smallest_disc,
            64 << 20,
            2 * 64 * 8,
            false,
            Some(100 << 30),
            &auto_opts,
        )
        .unwrap();
        assert_eq!(base_disc.storage, Storage::Disk);
        let (ref_disc, planned_disc) = refine_engram_plan(
            base_disc,
            std::slice::from_ref(&auto_group),
            &[64],
            false,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(
            (
                planned_disc.promotion.resident_tables,
                planned_disc.promotion.total_tables
            ),
            (1, 2)
        );
        assert_eq!(ref_disc.storage, Storage::Disk);
        // Leftover ~89 GiB after promoting 10 GiB table must clamp to 4 GiB discrete RowCache cap.
        assert_eq!(ref_disc.cache_bytes, 4 << 30);

        // Unified memory auto-Disk promotion: 20 GiB surplus, tables [15 GiB + 512 MiB scales, 25 GiB + 512 MiB].
        let unified_group = (
            Index {
                tables: vec![
                    make_table(1, 15 * gib, 512 << 20),
                    make_table(14, 25 * gib, 512 << 20),
                ],
            },
            vec![0usize],
        );
        let smallest_uni = crate::engram::smallest_logical_table_promo_bytes(
            std::slice::from_ref(&unified_group),
            false,
        )
        .unwrap();
        assert_eq!(smallest_uni, (15 << 30) + (512 << 20));
        let base_uni = plan_engram_host_memory_with_budget(
            true,
            true,
            40 << 30,
            1 << 30,
            smallest_uni,
            64 << 20,
            2 * 64 * 8,
            true,
            Some(20 << 30),
            &auto_opts,
        )
        .unwrap();
        assert_eq!(base_uni.storage, Storage::Disk);
        let (ref_uni, planned_uni) = refine_engram_plan(
            base_uni,
            std::slice::from_ref(&unified_group),
            &[64],
            true,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(planned_uni.promotion.resident_tables, 1);
        assert_eq!(ref_uni.storage, Storage::Disk);
        // Leftover ~4.4 GiB after promoting 15.5 GiB logical table clamps to 1 GiB unified cap.
        assert_eq!(ref_uni.cache_bytes, 1 << 30);

        // Sharded TP4 logical group: 4 shards x 2 GiB = 8 GiB logical table (not 2 GiB per shard).
        let shard = (
            Index {
                tables: vec![make_table(1, 2 * gib, 128 << 20)],
            },
            vec![0usize],
        );
        let tp4_groups = vec![shard.clone(), shard.clone(), shard.clone(), shard];
        assert_eq!(
            crate::engram::smallest_logical_table_promo_bytes(&tp4_groups, true).unwrap(),
            8 << 30
        );
        assert_eq!(
            crate::engram::smallest_logical_table_promo_bytes(&tp4_groups, false).unwrap(),
            (8 << 30) + (512 << 20)
        );
        // If auto-Disk promotion is handed a budget below every logical table (e.g. 7 GiB < 8 GiB),
        // refine_engram_plan promotes zero tables and caps RowCache at 4 GiB.
        let base_under = plan_engram_host_memory_with_budget(
            true,
            true,
            8 << 30,
            512 << 20,
            2 << 30, // deliberately smaller than 8 GiB logical table to test RowCache cap guard
            64 << 20,
            4 * 64 * 8,
            false,
            Some(7 << 30),
            &auto_opts,
        )
        .unwrap();
        assert_eq!(base_under.storage, Storage::Disk);
        let (ref_under, planned_under) = refine_engram_plan(
            base_under,
            &tp4_groups,
            &[64, 64, 64, 64],
            false,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(planned_under.promotion.resident_tables, 0);
        assert_eq!(ref_under.storage, Storage::Disk);
        assert_eq!(ref_under.cache_bytes, 4 << 30);
    }

    #[test]
    fn policy_waterfalls_refine_unified_disk_promotion_and_thresholds() {
        use super::super::policy::{
            DiscreteHostMemoryRequest, EmbeddingProfile, UnifiedMemoryRequest,
            plan_discrete_host_memory, plan_unified_memory,
        };
        use crate::engram::{Index, Plane, Planes, Storage, Table};

        let gib = 1usize << 30;
        let gib_u64 = 1u64 << 30;
        let mib_u64 = 1u64 << 20;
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
            prefetch: Some((format!("p{layer}"), 64)),
        };
        let group = (
            Index {
                tables: vec![
                    make_table(1, 10 * gib, 512 << 20),
                    make_table(14, 20 * gib, 512 << 20),
                ],
            },
            vec![0usize],
        );
        let weight_bytes = 30 * gib_u64;
        let scale_bytes = gib_u64;
        let staging_bytes = 64 * mib_u64;
        let prefetch_queue_bytes = 2 * 64 * 8;
        let auto_opts = LoadOptions::default();

        // 1. Unified-memory waterfall (`plan_unified_memory` -> `engram_host_plan_from_resolved`
        //    -> `refine_engram_plan`):
        let smallest_uni = crate::engram::smallest_logical_table_promo_bytes(
            std::slice::from_ref(&group),
            false,
        )
        .unwrap();
        assert_eq!(smallest_uni, 10 * gib_u64 + 512 * mib_u64);
        let uni_profile = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: true,
            has_prefetch_mailboxes: true,
            weight_bytes,
            scale_bytes,
            smallest_table_weight_bytes: smallest_uni,
            staging_and_queue_bytes: staging_bytes + prefetch_queue_bytes,
        };

        // 1a. Partial surplus (18 GiB above KV): promotes 1/2 tables (10.5 GiB), clamps leftover
        //     row cache to 1 GiB unified cap, defers row cache, and reports exact next threshold
        //     including scales (31 GiB).
        let uni_partial = plan_unified_memory(UnifiedMemoryRequest {
            memory: MemorySnapshot {
                free: 90 * gib_u64,
                total: 128 * gib_u64,
            },
            memory_limit: Some(MemoryLimit::Reserve(0)),
            default_headroom: 0,
            fixed_model_bytes: 40 * gib_u64,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 32 * gib_u64,
            embedding: uni_profile,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(uni_partial.surplus_above_kv, 18 * gib_u64);
        let base_uni_partial = engram_host_plan_from_resolved(
            true,
            uni_partial.embedding,
            weight_bytes,
            scale_bytes,
            staging_bytes,
            prefetch_queue_bytes,
        )
        .unwrap();
        let (ref_uni_partial, planned_uni_partial) = refine_engram_plan(
            base_uni_partial,
            std::slice::from_ref(&group),
            &[64],
            true,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(ref_uni_partial.storage, Storage::Disk);
        assert!(!ref_uni_partial.resident_scales);
        assert_eq!(
            (
                planned_uni_partial.promotion.resident_tables,
                planned_uni_partial.promotion.total_tables
            ),
            (1, 2)
        );
        assert_eq!(ref_uni_partial.resident_bytes, 10 * gib_u64 + 512 * mib_u64);
        assert_eq!(ref_uni_partial.cache_bytes, gib_u64);
        assert!(ref_uni_partial.defer_row_cache);
        assert!(ref_uni_partial.prefetch_enabled);
        assert_eq!(ref_uni_partial.prefetch_queue_bytes, 64 * 8);
        assert_eq!(
            planned_uni_partial.promotion.next_promotion_bytes,
            Some(31 * gib_u64)
        );
        assert_eq!(planned_uni_partial.promotion.all_tables_ram_bytes, 31 * gib_u64);

        // 1b. Tight surplus (4 GiB < 10.5 GiB smallest table): 0/2 promoted, 1 GiB capped row
        //     cache, next threshold is 10.5 GiB.
        let uni_small = plan_unified_memory(UnifiedMemoryRequest {
            memory: MemorySnapshot {
                free: 76 * gib_u64,
                total: 128 * gib_u64,
            },
            memory_limit: Some(MemoryLimit::Reserve(0)),
            default_headroom: 0,
            fixed_model_bytes: 40 * gib_u64,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 32 * gib_u64,
            embedding: uni_profile,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        let base_uni_small = engram_host_plan_from_resolved(
            true,
            uni_small.embedding,
            weight_bytes,
            scale_bytes,
            staging_bytes,
            prefetch_queue_bytes,
        )
        .unwrap();
        let (ref_uni_small, planned_uni_small) = refine_engram_plan(
            base_uni_small,
            std::slice::from_ref(&group),
            &[64],
            true,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(ref_uni_small.storage, Storage::Disk);
        assert_eq!(planned_uni_small.promotion.resident_tables, 0);
        assert_eq!(ref_uni_small.resident_bytes, 0);
        // Proportional integer split across 2 unequal tables drops at most 1 byte of remainder.
        assert!(ref_uni_small.cache_bytes <= gib_u64 && ref_uni_small.cache_bytes >= gib_u64 - 2);
        assert!(ref_uni_small.defer_row_cache);
        assert_eq!(
            planned_uni_small.promotion.next_promotion_bytes,
            Some(10 * gib_u64 + 512 * mib_u64)
        );

        // 1c. Explicit `--embedding-table-cache-size 32G` under `auto` fits all tables:
        //     `all_tables_fit` zeroes row cache, prefetch, and deferral, and refinement promotes 2/2.
        let mut auto_explicit_all = LoadOptions::default();
        auto_explicit_all.embedding_table_cache_bytes = Some(32 * gib_u64);
        let uni_explicit_all = plan_unified_memory(UnifiedMemoryRequest {
            memory: MemorySnapshot {
                free: 76 * gib_u64,
                total: 128 * gib_u64,
            },
            memory_limit: Some(MemoryLimit::Reserve(0)),
            default_headroom: 0,
            fixed_model_bytes: 40 * gib_u64,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 32 * gib_u64,
            embedding: uni_profile,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: auto_explicit_all.embedding_table_cache_bytes,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        let base_uni_all = engram_host_plan_from_resolved(
            true,
            uni_explicit_all.embedding,
            weight_bytes,
            scale_bytes,
            staging_bytes,
            prefetch_queue_bytes,
        )
        .unwrap();
        assert_eq!(base_uni_all.cache_bytes, 0);
        assert!(!base_uni_all.defer_row_cache);
        assert!(!base_uni_all.prefetch_enabled);
        let (ref_uni_all, planned_uni_all) = refine_engram_plan(
            base_uni_all,
            std::slice::from_ref(&group),
            &[64],
            true,
            &auto_explicit_all,
        )
        .unwrap();
        assert_eq!(ref_uni_all.storage, Storage::Disk);
        assert_eq!(
            (
                planned_uni_all.promotion.resident_tables,
                planned_uni_all.promotion.total_tables
            ),
            (2, 2)
        );
        assert_eq!(planned_uni_all.promotion.next_promotion_bytes, None);
        assert_eq!(ref_uni_all.resident_bytes, 31 * gib_u64);
        assert_eq!(ref_uni_all.cache_bytes, 0);
        assert!(!ref_uni_all.defer_row_cache);

        // 2. Discrete-GPU waterfall (`plan_discrete_host_memory` -> `engram_host_plan_from_resolved`
        //    -> `refine_engram_plan`):
        let smallest_disc = crate::engram::smallest_logical_table_promo_bytes(
            std::slice::from_ref(&group),
            true,
        )
        .unwrap();
        assert_eq!(smallest_disc, 10 * gib_u64);
        let disc_profile = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: true,
            has_prefetch_mailboxes: true,
            weight_bytes,
            scale_bytes,
            smallest_table_weight_bytes: smallest_disc,
            staging_and_queue_bytes: staging_bytes + prefetch_queue_bytes,
        };
        // 64 GiB free - 40 GiB HOST_POOL = 24 GiB for embeddings -> promotes L1 (10 GiB weights)
        // + keeps scales resident (1 GiB), clamps leftover ~12.9 GiB row cache to 4 GiB discrete cap,
        // and reports weight-only next threshold (30 GiB).
        let disc_plan = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 64 * gib_u64,
            host_ram_total: 64 * gib_u64,
            apply_host_reserve: false,
            wddm_non_local_budget: None,
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 4_096,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: 2_048,
            spillable_bytes_per_page_per_rank: 4 * mib_u64,
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 40 * gib_u64,
            embedding: disc_profile,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        let base_disc = engram_host_plan_from_resolved(
            true,
            disc_plan.embedding,
            weight_bytes,
            scale_bytes,
            staging_bytes,
            prefetch_queue_bytes,
        )
        .unwrap();
        let (ref_disc, planned_disc) = refine_engram_plan(
            base_disc,
            std::slice::from_ref(&group),
            &[64],
            false,
            &auto_opts,
        )
        .unwrap();
        assert_eq!(ref_disc.storage, Storage::Disk);
        assert!(ref_disc.resident_scales);
        assert!(!ref_disc.defer_row_cache);
        assert_eq!(
            (
                planned_disc.promotion.resident_tables,
                planned_disc.promotion.total_tables
            ),
            (1, 2)
        );
        assert_eq!(ref_disc.resident_bytes, 11 * gib_u64);
        assert_eq!(ref_disc.cache_bytes, 4 * gib_u64);
        assert_eq!(
            planned_disc.promotion.next_promotion_bytes,
            Some(30 * gib_u64)
        );
        assert_eq!(planned_disc.promotion.all_tables_ram_bytes, 30 * gib_u64);

        // Explicit `Storage::Disk` with 18 GiB budget does NOT clamp leftover 8 GiB row cache to 4 GiB.
        let mut explicit_disc_opts = LoadOptions::default();
        explicit_disc_opts.embedding_table_storage = Some(Storage::Disk);
        explicit_disc_opts.embedding_table_cache_bytes = Some(18 * gib_u64);
        let disc_explicit = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 64 * gib_u64,
            host_ram_total: 64 * gib_u64,
            apply_host_reserve: false,
            wddm_non_local_budget: None,
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 4_096,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: 2_048,
            spillable_bytes_per_page_per_rank: 4 * mib_u64,
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 40 * gib_u64,
            embedding: disc_profile,
            explicit_embedding_storage: explicit_disc_opts.embedding_table_storage,
            explicit_embedding_cache_bytes: explicit_disc_opts.embedding_table_cache_bytes,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        let base_disc_explicit = engram_host_plan_from_resolved(
            true,
            disc_explicit.embedding,
            weight_bytes,
            scale_bytes,
            staging_bytes,
            prefetch_queue_bytes,
        )
        .unwrap();
        let (ref_disc_explicit, planned_disc_explicit) = refine_engram_plan(
            base_disc_explicit,
            std::slice::from_ref(&group),
            &[64],
            false,
            &explicit_disc_opts,
        )
        .unwrap();
        assert_eq!(planned_disc_explicit.promotion.resident_tables, 1);
        assert_eq!(ref_disc_explicit.cache_bytes, 8 * gib_u64);
    }

    #[test]
    fn proc_status_vm_swap_parsing_and_engram_swap_warning() {
        let status = "\
Name:\tflare
VmRSS:\t111315912 kB
RssAnon:\t19647156 kB
VmSwap:\t  1452032 kB
Threads:\t48
";
        assert_eq!(parse_proc_status_vm_swap(status), Some(1_452_032 * 1024));
        assert_eq!(parse_proc_status_vm_swap("VmSwap:\t       0 kB\n"), Some(0));
        assert_eq!(parse_proc_status_vm_swap("VmRSS:\t1024 kB\n"), None);
        for malformed in [
            "VmSwap: 1024 MB\n",
            "VmSwap: 1024 kB extra\n",
            "VmSwap: abc kB\n",
            "VmSwap: 18446744073709551615 kB\n",
        ] {
            assert_eq!(
                parse_proc_status_vm_swap(malformed),
                None,
                "input={malformed:?}"
            );
        }

        // No warning when row cache is disabled or swap is below threshold.
        assert_eq!(engram_swap_warning(1 << 30, 0, true), None);
        assert_eq!(engram_swap_warning(0, 22 << 30, true), None);
        assert_eq!(
            engram_swap_warning(ENGRAM_SWAP_WARN_THRESHOLD - 1, 22 << 30, true),
            None
        );

        let integrated_warning = engram_swap_warning(1536 << 20, 22 << 30, true)
            .expect("expected warning when VmSwap meets threshold with active row cache");
        assert!(integrated_warning.contains("1536 MiB"), "{integrated_warning}");
        assert!(integrated_warning.contains("22528 MiB"), "{integrated_warning}");
        assert!(
            integrated_warning.contains("--embedding-table-cache-size"),
            "{integrated_warning}"
        );
        assert!(
            integrated_warning.contains("--memory-limit"),
            "{integrated_warning}"
        );

        let discrete_warning = engram_swap_warning(1536 << 20, 22 << 30, false)
            .expect("expected discrete warning when VmSwap meets threshold");
        assert!(
            discrete_warning.contains("--embedding-table-cache-size"),
            "{discrete_warning}"
        );
        assert!(
            !discrete_warning.contains("--memory-limit"),
            "{discrete_warning}"
        );
    }

    #[test]
    fn min_device_pool_bytes_rounds_up_to_alignment_and_sums_pools() {
        let mut p = core(4096, 4096, 16);
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 0);
        // 128 * 2_764_800 = 353_894_400 B (337.5 MiB) rounds up to 338 MiB at 2 MiB alignment.
        p.allocations.push(Allocation {
            name: "pool_a".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 128,
                maximum: 24576,
                pin_in_device: false,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 338 << 20);
        p.allocations.push(Allocation {
            name: "pool_b".into(),
            memory: Memory::Device,
            address: Some(0x8A00_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 4096,
                minimum: 1,
                maximum: 1024,
                pin_in_device: false,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 340 << 20);
    }

    #[test]
    fn online_l0_reserve_pages_preserves_off_and_protects_one_context_when_extended() {
        let context = 131_072u64;
        let page_tokens = 128u64;
        let active = 4u64;
        let draft_offset = 2u64;
        let virtual_pages = 16_384u64;

        // Off preserves the existing 8,192-token-per-request floor.
        let off = online_l0_reserve_pages(OnlineL0Reserve {
            extend: KvCacheExtend::Off,
            eligible: true,
            context,
            active,
            physical_page_tokens: page_tokens,
            logical_page_tokens: page_tokens,
            draft_page_offset: draft_offset,
            virtual_pages,
            ceiling: None,
        })
        .unwrap();
        assert_eq!(off, active * (8192 / page_tokens));

        // Ineligible (integrated GPU, unsupported host VMM, or zero host RAM) is a strict no-op.
        let ineligible = online_l0_reserve_pages(OnlineL0Reserve {
            extend: KvCacheExtend::Auto,
            eligible: false,
            context,
            active,
            physical_page_tokens: page_tokens,
            logical_page_tokens: page_tokens,
            draft_page_offset: draft_offset,
            virtual_pages,
            ceiling: None,
        })
        .unwrap();
        assert_eq!(ineligible, off);

        // Auto/Ram/Tokens reserve one full prepared context plus per-request draft pages when eligible.
        for extend in [
            KvCacheExtend::Auto,
            KvCacheExtend::Ram,
            KvCacheExtend::Tokens(NonZeroU64::new(2_000_000).unwrap()),
        ] {
            let pages = online_l0_reserve_pages(OnlineL0Reserve {
                extend,
                eligible: true,
                context,
                active,
                physical_page_tokens: page_tokens,
                logical_page_tokens: page_tokens,
                draft_page_offset: draft_offset,
                virtual_pages,
                ceiling: None,
            })
            .unwrap();
            assert_eq!(pages, context / page_tokens + active * draft_offset);
        }

        // Clamps to virtual_pages when prepared extent is smaller than one context.
        let clamped = online_l0_reserve_pages(OnlineL0Reserve {
            extend: KvCacheExtend::Auto,
            eligible: true,
            context,
            active,
            physical_page_tokens: page_tokens,
            logical_page_tokens: page_tokens,
            draft_page_offset: draft_offset,
            virtual_pages: 512,
            ceiling: None,
        })
        .unwrap();
        assert_eq!(clamped, 512);

        // Sequence-parallel sharding (logical_page_tokens = 2 * physical_page_tokens) reserves
        // one logical context (1024 pages), not two (2048 pages).
        let sp_sharded = online_l0_reserve_pages(OnlineL0Reserve {
            extend: KvCacheExtend::Auto,
            eligible: true,
            context,
            active,
            physical_page_tokens: 64,
            logical_page_tokens: 128,
            draft_page_offset: draft_offset,
            virtual_pages,
            ceiling: None,
        })
        .unwrap();
        assert_eq!(sp_sharded, context / 128 + active * draft_offset);
    }

    #[test]
    fn converge_host_kv_plan_covers_auto_ram_tokens_ceiling_and_peer_readers() {
        // 1 MiB per KV page across 1 plane (2 MiB VMM alignment), 4 MiB per row, 1024 virtual pages.
        let align = 2usize << 20;
        let mut p = core(4 << 20, 1 << 20, 1024);
        for alloc in &mut p.allocations {
            alloc.alignment = align;
            if let Some(sizing) = alloc.sizing.as_mut() {
                if sizing.capacity == 0 {
                    sizing.maximum = 64;
                } else if sizing.capacity == 1 {
                    sizing.maximum = 1024;
                }
            }
        }
        let cores = [p];
        let avail = [16u64 << 30];
        let active = 1u64;
        let width = 4u64; // execution = 1 + 1 * 4 = 5
        let page_tokens = 128u64;
        let device_pages = 128u64;
        let device_rows = 12u64;
        let host_ram = 512u64 << 20; // 512 MiB available host RAM
        let run = |extend, page_t, page_w, ceiling, ram, ranks, readers, vmm| {
            converge_unreplicated(
                &cores,
                &avail,
                HostKvPlanRequest {
                    extend,
                    initial_device_pages: device_pages,
                    initial_rows: device_rows,
                    active,
                    width,
                    page_tokens: page_t,
                    page_width: page_w,
                    virtual_pages: 1024,
                    ceiling,
                    auto_floor_pages: 384,
                    host_ram_available: ram,
                    local_ranks: ranks,
                    host_pt_budget: HostPtBudget::uniform(readers),
                    host_vmm_supported: vmm,
                },
                |_, _| Some(0),
            )
        };

        // Off leaves everything unchanged.
        let off = run(KvCacheExtend::Off, page_tokens, page_tokens, None, host_ram, 1, 1, true).unwrap();
        assert_eq!(off.host_pages, 0);
        assert_eq!(off.total_rows, device_rows);

        // Auto on unsupported/integrated GPU is a clean no-op.
        let auto_unsup = run(KvCacheExtend::Auto, page_tokens, page_tokens, None, host_ram, 1, 1, false).unwrap();
        assert_eq!(auto_unsup.host_pages, 0);

        // Guarded Auto on discrete GPU spills strictly up to `auto_floor_pages` (384 - 128 = 256
        // extra pages) even when more host RAM (512 MiB) is available.
        let auto = run(KvCacheExtend::Auto, page_tokens, page_tokens, None, host_ram, 1, 1, true).unwrap();
        assert_eq!(auto.device_pages, device_pages);
        assert_eq!(auto.host_pages, 256);
        assert_eq!(auto.host_bytes_per_rank, 256 << 20);
        assert_eq!(auto.device_page_table_bytes, (256u64 << 20).div_ceil(256));
        assert!(auto.total_rows > device_rows);

        // When device VRAM already meets `auto_floor_pages`, Auto commits zero host pages and
        // pays zero GPU page-table overhead.
        let auto_floor_met = converge_unreplicated(
            &cores,
            &avail,
            HostKvPlanRequest {
                extend: KvCacheExtend::Auto,
                initial_device_pages: device_pages,
                initial_rows: device_rows,
                active,
                width,
                page_tokens,
                page_width: page_tokens,
                virtual_pages: 1024,
                ceiling: None,
                auto_floor_pages: device_pages,
                host_ram_available: host_ram,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(auto_floor_met.host_pages, 0);
        assert_eq!(auto_floor_met.device_page_table_bytes, 0);

        // Multi-rank peer readers scale GPU page-table overhead linearly with importing GPUs.
        let auto_tp4 = run(KvCacheExtend::Auto, page_tokens, page_tokens, None, host_ram * 4, 4, 4, true).unwrap();
        assert_eq!(
            auto_tp4.device_page_table_bytes,
            (256u64 << 20).saturating_mul(4).div_ceil(256)
        );

        // Explicit --kv-cache-limit ceiling bounds Auto/Ram and rejects conflicting Tokens targets.
        let ceiling_128 = Some(PageLimit { minimum: 64, maximum: 128 });
        let auto_capped_by_vram = run(KvCacheExtend::Auto, page_tokens, page_tokens, ceiling_128, host_ram, 1, 1, true).unwrap();
        assert_eq!(auto_capped_by_vram.host_pages, 0);

        let ceiling_200 = Some(PageLimit { minimum: 64, maximum: 200 });
        let auto_capped_partial = run(KvCacheExtend::Auto, page_tokens, page_tokens, ceiling_200, host_ram, 1, 1, true).unwrap();
        assert_eq!(auto_capped_partial.host_pages, 72);

        let tok_conflict = run(
            KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
            page_tokens, page_tokens, ceiling_200, host_ram, 1, 1, true,
        ).unwrap_err();
        assert!(tok_conflict.to_string().contains("--kv-cache-limit"), "{tok_conflict}");

        // Sequence-parallel sharding (physical=64, logical=128): --kv-cache-limit 65536 and
        // --kv-cache-extend 65536 agree on 512 logical pages (128 device + 384 host).
        let sp_ceiling = page_ceiling_for_draft(
            KvCacheLimit::Tokens(NonZeroU64::new(65_536).unwrap()),
            false,
            131_072,
            1,
            128,
            0,
        ).unwrap();
        let sp_plan = run(
            KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
            64, 128, sp_ceiling, host_ram, 1, 1, true,
        ).unwrap();
        assert_eq!(sp_plan.device_pages + sp_plan.host_pages, 512);
        assert_eq!(sp_plan.host_pages, 384);

        // Ram uses full available host RAM (512 MiB = 512 extra pages).
        let ram = run(KvCacheExtend::Ram, page_tokens, page_tokens, None, host_ram, 1, 1, true).unwrap();
        assert_eq!(ram.host_pages, 512);
        assert_eq!(ram.host_bytes_per_rank, 512 << 20);

        // Ram fails cleanly on unsupported/integrated devices.
        assert!(run(KvCacheExtend::Ram, page_tokens, page_tokens, None, host_ram, 1, 1, false).is_err());

        // Tokens target satisfied by device VRAM + host RAM (512 pages = 65,536 tokens).
        let tok_ok = run(
            KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
            page_tokens, page_tokens, None, host_ram, 1, 1, true,
        ).unwrap();
        assert_eq!(tok_ok.device_pages, 128);
        assert_eq!(tok_ok.host_pages, 384);
        assert_eq!(tok_ok.limiting, Some("kv-cache-extend"));

        // Tokens target already satisfied by device VRAM requires 0 host pages even without host VMM.
        let tok_device = run(
            KvCacheExtend::Tokens(NonZeroU64::new(16_384).unwrap()),
            page_tokens, page_tokens, None, 0, 1, 1, false,
        ).unwrap();
        assert_eq!(tok_device.host_pages, 0);

        // Tokens target exceeding host RAM fails clearly.
        assert!(run(
            KvCacheExtend::Tokens(NonZeroU64::new(100_000).unwrap()),
            page_tokens, page_tokens, None, host_ram, 1, 1, true,
        ).is_err());

        // Tokens target exceeding prepared virtual extent fails clearly.
        assert!(run(
            KvCacheExtend::Tokens(NonZeroU64::new(200_000).unwrap()),
            page_tokens, page_tokens, None, 4 << 30, 1, 1, true,
        ).is_err());
    }

    #[test]
    fn heterogeneous_local_and_cluster_device_pages_preserve_per_rank_tier_backing() {
        use crate::execution::RankStream;
        use crate::execution::rendezvous::{agree_device_pages, propose_device_pages};
        use std::net::{TcpListener, TcpStream};

        // Rank 0 has 300 local VRAM pages; rank 1 has 100 local VRAM pages; agreed total is 512.
        let total_pages = 512u64;
        let rank0_local = 300u64;
        let rank1_local = 100u64;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer_stream = TcpStream::connect(addr).unwrap();
        let (root_stream, _) = listener.accept().unwrap();
        let mut root = RankStream::from(root_stream);
        let mut peer = RankStream::from(peer_stream);
        let peer_thread = std::thread::spawn(move || propose_device_pages(&mut peer, rank1_local));
        let cluster_root = agree_device_pages(std::slice::from_mut(&mut root), rank0_local).unwrap();
        let cluster_peer = peer_thread.join().unwrap().unwrap();
        assert_eq!(cluster_root, 100);
        assert_eq!(cluster_peer, 100);

        // Each rank backs only its own [local_device_pages, total_pages) range in host VMM, while
        // the scheduler's cluster_device_pages boundary stays at the cluster minimum (100).
        let align = 2usize << 20;
        let mut p = core(4 << 20, 1 << 20, 1024);
        for alloc in &mut p.allocations {
            alloc.alignment = align;
        }
        let rank0_host_bytes = host_tier_kv_bytes(&p, rank0_local, total_pages).unwrap();
        let rank1_host_bytes = host_tier_kv_bytes(&p, rank1_local, total_pages).unwrap();
        assert_eq!(rank0_host_bytes, (total_pages - rank0_local) * (1 << 20));
        assert_eq!(rank1_host_bytes, (total_pages - rank1_local) * (1 << 20));
        assert!(rank0_host_bytes < rank1_host_bytes);
        assert!(cluster_root < rank0_local);
        assert_eq!(cluster_peer, rank1_local);
    }

    #[test]
    fn zero_kv_state_rows_only_sizing_skips_kv_floor_and_returns_zero_pages() {
        let req = min_cache_requirement(
            KvCacheLimit::Memory,
            false,
            512,
            4,
            1,
            0,
            0,
            0,
            4 << 20,
            2 << 20,
            16,
            &[],
            None,
        )
        .unwrap();
        assert_eq!(req.execution_rows, 5);
        assert_eq!(req.minimum_pages, 0);
        assert_eq!(req.kv_bytes, 0);
        // 5 rows * 4 MiB = 20 MiB minus 2 MiB saved by sentinel aliasing on null row 0.
        assert_eq!(req.state_bytes, 18 << 20);

        // STATE_ROWS-only Core with no KV_PAGES allocations and page_tokens == 0.
        let mut state_only = core(4 << 20, 4096, 16);
        state_only
            .allocations
            .retain(|a| a.sizing.as_ref().is_none_or(|s| s.capacity != 1));
        for a in &mut state_only.allocations {
            if a.sizing.as_ref().is_some_and(|s| s.capacity == 0) {
                a.alignment = 2 << 20;
            }
        }
        let (rows, pages, snapshots) = capacities(
            std::slice::from_ref(&state_only),
            &[20 << 20],
            4,
            1,
            0,
            None,
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!((rows, pages, snapshots), (5, 0, 0));

        // Insufficient state-row memory budget fails cleanly.
        assert!(
            capacities(
                std::slice::from_ref(&state_only),
                &[16 << 20],
                4,
                1,
                0,
                None,
                |_, _| Some(0),
            )
            .is_err()
        );
    }

    fn split_plane_core(
        align: usize,
        row_unit: u64,
        row_max: u64,
        planes: &[(&str, u64, u64, bool)],
    ) -> Core {
        let mut allocations = vec![Allocation {
            name: "state".into(),
            nbytes: 0,
            alignment: align,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x1_0000_0000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 0,
                unit_bytes: row_unit,
                minimum: 0,
                maximum: row_max,
                pin_in_device: false,
            }),
        }];
        let mut cursor = 0x2_0000_0000u64;
        for &(name, unit, maximum, pin) in planes {
            allocations.push(Allocation {
                name: name.into(),
                nbytes: 0,
                alignment: align,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(cursor),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity: 1,
                    unit_bytes: unit,
                    minimum: 0,
                    maximum,
                    pin_in_device: pin,
                }),
            });
            cursor += 0x10_0000_0000;
        }
        Core {
            architecture: [12, 0],
            allocations,
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            resources: Default::default(),
            events: vec![],
            strided_initializers: vec![],
            external_extents: vec![],
        }
    }

    #[test]
    fn per_plane_device_pin_unlocks_tenx_capacity_with_exact_conservation() {
        // Realistic sparse-attention geometry: 128 KiB/page pinned index plane + 2 MiB/page
        // spillable KV payload plane (16:1 ratio), 2 MiB VMM granule, 16 GiB VRAM budget,
        // 256 GiB host RAM.
        let align = 2usize << 20;
        let max_pages = 131_072u64;
        let core = split_plane_core(
            align,
            2 << 20,
            4096,
            &[
                ("index_plane", 128 << 10, max_pages, true),
                ("kv_plane", 2 << 20, max_pages, false),
            ],
        );
        let cores = [core];
        let vram_budget = 16u64 << 30;
        let host_ram = 256u64 << 30;
        let active = 1u64;
        let width = 1u64;
        let page_tokens = 64u64;
        let execution = execution_row_count(active, width).unwrap();

        let (init_rows, init_dev_pages, _) = capacities(
            &cores,
            &[vram_budget],
            active,
            width,
            page_tokens,
            None,
            |_, _| Some(0),
        )
        .unwrap();

        // Extend with Ram mode: pinned index plane stays 100% in VRAM, KV plane spills to Host VMM.
        let plan = converge_unreplicated(
            &cores,
            &[vram_budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: init_dev_pages,
                initial_rows: init_rows,
                active: active,
                width: width,
                page_tokens: page_tokens,
                page_width: page_tokens,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: host_ram,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();

        let total_pages = plan.device_pages + plan.host_pages;
        assert!(
            total_pages >= init_dev_pages * 10,
            "expected >=10x effective page capacity: init={init_dev_pages}, total={total_pages}"
        );
        assert!(plan.device_pages >= minimum_kv_pages(active, page_tokens, None).unwrap());
        assert!(plan.device_pages < init_dev_pages);

        // Verify exact byte conservation and VRAM + host RAM budget compliance.
        let dev_kv = device_tier_kv_bytes(&cores[0], plan.device_pages, total_pages).unwrap();
        let host_kv = host_tier_kv_bytes(&cores[0], plan.device_pages, total_pages).unwrap();
        let full_kv = bytes(&cores[0], 1, total_pages).unwrap();
        assert_eq!(dev_kv + host_kv, full_kv);
        assert_eq!(host_kv, plan.host_bytes_per_rank);
        let row_bytes = row_backing_bytes(&cores[0], execution).unwrap();
        assert!(
            row_bytes + dev_kv + plan.device_page_table_bytes <= vram_budget,
            "exceeded VRAM budget: need={} > budget={vram_budget}",
            row_bytes + dev_kv + plan.device_page_table_bytes
        );
        assert!(host_kv <= host_ram);

        // Verify Layout::split_host_tier_with_pins matches tier byte accounting identically.
        let geom = cache_geometry(&cores[0], page_tokens, plan.total_rows, total_pages, None).unwrap();
        let pins = super::super::cache_memory::pinned_kv_planes(&cores[0], &geom).unwrap();
        assert_eq!(pins, vec![true, false]);
        let mut layout = super::super::cache_memory::Layout::new(
            &geom,
            execution,
            &[align as u64, align as u64],
            align as u64,
        )
        .unwrap();
        layout
            .split_host_tier_with_pins(&geom, plan.device_pages, &pins)
            .unwrap();
        let (layout_dev, layout_host) = layout.tier_bytes();
        assert_eq!(layout_dev, row_bytes + dev_kv);
        assert_eq!(layout_host, host_kv);
    }

    #[test]
    fn converge_host_kv_plan_handles_heavy_pin_ratio_and_all_pinned_guards() {
        let align = 2usize << 20;
        let max_pages = 4096u64;
        // 90% pinned plane + 10% spillable plane: exact binary search converges without oscillation.
        let heavy_pin = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("heavy_pin", 900 << 10, max_pages, true),
                ("small_spill", 100 << 10, max_pages, false),
            ],
        );
        let budget = 512u64 << 20;
        let (init_rows, init_dev, _) =
            capacities(&[heavy_pin], &[budget], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let core_ref = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("heavy_pin", 900 << 10, max_pages, true),
                ("small_spill", 100 << 10, max_pages, false),
            ],
        );
        let plan = converge_unreplicated(
            &[core_ref],
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        let total = plan.device_pages + plan.host_pages;
        assert!(total > init_dev);
        assert_eq!(plan.limiting, Some("pinned device KV VRAM"));
        let check_core = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("heavy_pin", 900 << 10, max_pages, true),
                ("small_spill", 100 << 10, max_pages, false),
            ],
        );
        let exec = execution_row_count(1, 1).unwrap();
        let dev_need = row_backing_bytes(&check_core, exec).unwrap()
            + device_tier_kv_bytes(&check_core, plan.device_pages, total).unwrap()
            + plan.device_page_table_bytes;
        assert!(dev_need <= budget);

        // Tokens request exceeding pinned-plane VRAM headroom must fail explicitly.
        let err = converge_unreplicated(
            &[check_core],
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(NonZeroU64::new(max_pages * 64).unwrap()),
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .expect_err("tokens target exceeding pinned VRAM headroom must fail");
        assert!(err.to_string().contains("pinned KV planes"));

        // All-planes-pinned core: Auto/Ram are no-ops; Tokens beyond device VRAM fails cleanly.
        let all_pinned = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("p0", 512 << 10, max_pages, true),
                ("p1", 512 << 10, max_pages, true),
            ],
        );
        let auto_noop = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Auto,
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: max_pages,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(auto_noop.host_pages, 0);
        assert_eq!(auto_noop.device_pages, 256);

        let tok_err = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .expect_err("all-pinned core cannot spill past device VRAM");
        assert!(tok_err.to_string().contains("all KV planes are pinned in device VRAM"));

        // Nit 1: operator-facing VRAM error message has no embedded multiline whitespace gaps.
        assert!(!err.to_string().contains("  "), "unexpected double space in VRAM error: {err}");

        // SF3: all-pinned core still validates !host_vmm_supported, --kv-cache-limit, and
        // virtual_pages BEFORE returning the all-pinned host-VMM message.
        let ram_unsup = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: false,
            },
            |_, _| Some(0),
        )
        .expect_err("all-pinned --kv-cache-extend ram without host VMM must reject");
        assert!(ram_unsup.to_string().contains("host-backed CUDA VMM support"));

        let over_limit = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                auto_floor_pages: 0,
                extend: KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: Some(PageLimit {
                    minimum: 1,
                    maximum: 512,
                }),
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .expect_err("all-pinned target above --kv-cache-limit must report limit error");
        assert!(over_limit.to_string().contains("--kv-cache-limit"));

        let over_virtual = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(NonZeroU64::new((max_pages + 1) * 64).unwrap()),
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .expect_err("all-pinned target above prepared virtual_pages must report virtual extent error");
        assert!(over_virtual.to_string().contains("prepared KV virtual extent"));

        let tok_unsup = converge_unreplicated(
            std::slice::from_ref(&all_pinned),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: false,
            },
            |_, _| Some(0),
        )
        .expect_err("all-pinned Tokens without host VMM must report host VMM support error");
        assert!(tok_unsup.to_string().contains("host-backed CUDA VMM support"));

        // Nit 1: host-RAM shortfall message also has no embedded double spaces.
        let spill_core = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("p0", 128 << 10, max_pages, true),
                ("p1", 896 << 10, max_pages, false),
            ],
        );
        let ram_short = converge_unreplicated(
            std::slice::from_ref(&spill_core),
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(NonZeroU64::new(1024 * 64).unwrap()),
                initial_device_pages: 256,
                initial_rows: 64,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 20,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .expect_err("insufficient host RAM must fail");
        assert!(ram_short.to_string().contains("host RAM per rank for"));
        assert!(!ram_short.to_string().contains("  "), "unexpected double space in host RAM error: {ram_short}");
    }

    #[test]
    fn converge_host_kv_plan_charges_asymmetric_peer_pt_capture_growth_and_high_readers() {
        let align = 2usize << 20;
        let max_pages = 8192u64;
        // Rank 0 owns a large spillable plane; Rank 1 pins all its planes and has tight VRAM.
        // Rank 1 must still reserve GPU page-table VRAM for Rank 0's host-backed KV mappings.
        let rank0 = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("index", 128 << 10, max_pages, true),
                ("kv", 2 << 20, max_pages, false),
            ],
        );
        let rank1 = split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("index", 128 << 10, max_pages, true),
                ("kv", 128 << 10, max_pages, true),
            ],
        );
        let cores = [rank0, rank1];
        let exec = execution_row_count(1, 1).unwrap();
        let rank0_budget = 1u64 << 30;
        // Tight VRAM on rank 1: fits 512 pages of its pinned planes + rows + small headroom.
        let rank1_budget = row_backing_bytes(&cores[1], exec).unwrap()
            + bytes(&cores[1], 1, 1024).unwrap()
            + (16 << 20);
        let available = [rank0_budget, rank1_budget];
        let (init_rows, init_dev, _) =
            capacities(&cores, &available, 1, 1, 64, None, |_, _| Some(0)).unwrap();

        // Non-zero capture reserve that scales with total pages (not device pages).
        let capture = |_rank: usize, pages: u64| Some(pages.min(2048).saturating_mul(8 << 10));
        let plan = converge_unreplicated(
            &cores,
            &available,
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 64 << 30,
                local_ranks: 2,
                host_pt_budget: HostPtBudget::uniform(4),
                host_vmm_supported: true,
            },
            capture,
        )
        .unwrap();
        let total = plan.device_pages + plan.host_pages;
        assert!(total > init_dev);
        for (rank, (core, &budget)) in cores.iter().zip(&available).enumerate() {
            let need = row_backing_bytes(core, exec).unwrap()
                + device_tier_kv_bytes(core, plan.device_pages, total).unwrap()
                + capture(rank, total).unwrap()
                + plan.device_page_table_bytes;
            assert!(
                need <= budget,
                "rank {rank} exceeded budget with cross-rank PT + capture: {need} > {budget}"
            );
        }

        // High reader count (pt_readers > 256): fixed-point solver remains valid and never violates VRAM.
        let single = [split_plane_core(
            align,
            2 << 20,
            512,
            &[
                ("index", 128 << 10, max_pages, true),
                ("kv", 2 << 20, max_pages, false),
            ],
        )];
        let budget = 1u64 << 30;
        let (s_rows, s_dev, _) =
            capacities(&single, &[budget], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let high_pt_plan = converge_unreplicated(
            &single,
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: s_dev,
                initial_rows: s_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 64 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(300),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        let high_total = high_pt_plan.device_pages + high_pt_plan.host_pages;
        let high_need = row_backing_bytes(&single[0], exec).unwrap()
            + device_tier_kv_bytes(&single[0], high_pt_plan.device_pages, high_total).unwrap()
            + high_pt_plan.device_page_table_bytes;
        assert!(high_need <= budget);

        // Exact Tokens acceptance with high reader multiplier (pt_readers = 240):
        // With 2 MiB/page spillable KV, budget = 10,000 pages (+ fixed rows), target = 10,100 pages,
        // host budget = 1,600 pages: d = 8,500 + ceil(1,600 * 240 / 256) = 8,500 + 1,500 = 10,000 fits exactly.
        let exact_core = [split_plane_core(
            align,
            2 << 20,
            512,
            &[("kv", 2 << 20, 16_384, false)],
        )];
        let page_bytes = 2u64 << 20;
        let row_bytes = row_backing_bytes(&exact_core[0], exec).unwrap();
        let exact_budget = row_bytes + 10_000 * page_bytes;
        let (e_rows, e_dev, _) = capacities(
            &exact_core,
            &[exact_budget],
            1,
            1,
            1,
            Some(PageLimit { minimum: 1, maximum: 16_384 }),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(e_dev, 10_000);
        let exact_tok = converge_unreplicated(
            &exact_core,
            &[exact_budget],
            HostKvPlanRequest {
                auto_floor_pages: 0,
                extend: KvCacheExtend::Tokens(NonZeroU64::new(10_100).unwrap()),
                initial_device_pages: e_dev,
                initial_rows: e_rows,
                active: 1,
                width: 1,
                page_tokens: 1,
                page_width: 1,
                virtual_pages: 16_384,
                ceiling: Some(PageLimit { minimum: 1, maximum: 16_384 }),
                host_ram_available: 1_600 * page_bytes,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(240),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(exact_tok.device_pages, 8_500);
        assert_eq!(exact_tok.host_pages, 1_600);
        assert_eq!(exact_tok.device_page_table_bytes, 1_500 * page_bytes);

        // Exact O(log d) acceleration regression at pt_readers = 255:
        // budget = 40,000 pages (+ fixed rows), target = 40,128 pages, host = 32,768 pages ->
        // exact split is 7,360 device + 32,768 host + ceil(32,768 * 255 / 256) = 32,640 PT pages.
        let extreme_core = [split_plane_core(
            align,
            2 << 20,
            512,
            &[("kv", 2 << 20, 65_536, false)],
        )];
        let extreme_budget = row_backing_bytes(&extreme_core[0], exec).unwrap() + 40_000 * page_bytes;
        let (x_rows, x_dev, _) = capacities(
            &extreme_core,
            &[extreme_budget],
            1,
            1,
            1,
            Some(PageLimit { minimum: 1, maximum: 65_536 }),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(x_dev, 40_000);
        let extreme_tok = converge_unreplicated(
            &extreme_core,
            &[extreme_budget],
            HostKvPlanRequest {
                auto_floor_pages: 0,
                extend: KvCacheExtend::Tokens(NonZeroU64::new(40_128).unwrap()),
                initial_device_pages: x_dev,
                initial_rows: x_rows,
                active: 1,
                width: 1,
                page_tokens: 1,
                page_width: 1,
                virtual_pages: 65_536,
                ceiling: Some(PageLimit { minimum: 1, maximum: 65_536 }),
                host_ram_available: 32_768 * page_bytes,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(255),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(extreme_tok.device_pages, 7_360);
        assert_eq!(extreme_tok.host_pages, 32_768);
        assert_eq!(extreme_tok.device_page_table_bytes, 32_640 * page_bytes);

        // Impossible target at pt_readers = 256 (one page above device capacity) fails promptly in O(1).
        let impossible_256 = converge_unreplicated(
            &extreme_core,
            &[extreme_budget],
            HostKvPlanRequest {
                auto_floor_pages: 0,
                extend: KvCacheExtend::Tokens(NonZeroU64::new(40_001).unwrap()),
                initial_device_pages: x_dev,
                initial_rows: x_rows,
                active: 1,
                width: 1,
                page_tokens: 1,
                page_width: 1,
                virtual_pages: 65_536,
                ceiling: Some(PageLimit { minimum: 1, maximum: 65_536 }),
                host_ram_available: 32_768 * page_bytes,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(256),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        );
        assert!(impossible_256.is_err());

        // Asymmetric multi-rank variant of the exact pt_readers = 255 split: rank 1 has a smaller
        // spillable plane and ample VRAM, exercising the pure Tarski fixed-point loop to exact
        // convergence without an artificial iteration cap.
        let asym_extreme = [
            split_plane_core(align, 2 << 20, 512, &[("kv", 2 << 20, 65_536, false)]),
            split_plane_core(align, 2 << 20, 512, &[("kv", 1 << 20, 65_536, false)]),
        ];
        let asym_budgets = [extreme_budget, 256u64 << 30];
        let asym_tok = converge_unreplicated(
            &asym_extreme,
            &asym_budgets,
            HostKvPlanRequest {
                auto_floor_pages: 0,
                extend: KvCacheExtend::Tokens(NonZeroU64::new(40_128).unwrap()),
                initial_device_pages: x_dev,
                initial_rows: x_rows,
                active: 1,
                width: 1,
                page_tokens: 1,
                page_width: 1,
                virtual_pages: 65_536,
                ceiling: Some(PageLimit { minimum: 1, maximum: 65_536 }),
                host_ram_available: 2 * 32_768 * page_bytes,
                local_ranks: 2,
                host_pt_budget: HostPtBudget::uniform(255),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(asym_tok.device_pages, 7_360);
        assert_eq!(asym_tok.host_pages, 32_768);
        assert_eq!(asym_tok.device_page_table_bytes, 32_640 * page_bytes);

        // Fan-in peer import test: 4 owners (ranks 0..4) map their spillable KV plane onto
        // themselves and GPU 4, while GPU 4 has pin_in_device = true on its only KV plane (zero
        // host-VMM chunks, so GPU 4's STATE_ROWS cannot alias host memory) -> incoming host-PT
        // load on GPU 4 is strictly 4x host_kv (NOT 5x).
        let fan_cores: Vec<Core> = (0..5)
            .map(|r| {
                split_plane_core(
                    align,
                    2 << 20,
                    512,
                    &[("kv", 2 << 20, 4096, r == 4)],
                )
            })
            .collect();
        let fan_maps: Vec<std::collections::HashMap<u64, Vec<(usize, i32)>>> = (0..5)
            .map(|r| {
                let mut m = std::collections::HashMap::new();
                if r < 4 {
                    let kv_addr = fan_cores[r].allocations[1].address.unwrap();
                    m.insert(kv_addr, vec![(r, r as i32), (4, 4)]);
                }
                m
            })
            .collect();
        let map_refs: Vec<(i32, &std::collections::HashMap<u64, Vec<(usize, i32)>>)> = fan_maps
            .iter()
            .enumerate()
            .map(|(r, m)| (r as i32, m))
            .collect();
        let fan_budget = incoming_host_pt_budget_from_maps(&map_refs, &fan_cores, 5);
        assert_eq!(fan_budget.pt_bytes(10 << 30), (40u64 << 30).div_ceil(256));

        // Zero-snapshot core (row.maximum <= execution): STATE_ROWS emits 0 row-alias chunks,
        // so GPU page-table overhead stays at 1/256 (never doubled to 2/256).
        let zero_snap_core = split_plane_core(align, 2 << 20, 5, &[("kv", 2 << 20, 4096, false)]);
        let empty_map = std::collections::HashMap::new();
        let zero_snap_budget =
            incoming_host_pt_budget_from_maps(&[(0, &empty_map)], &[zero_snap_core], 5);
        assert_eq!(zero_snap_budget.pt_bytes(10 << 30), (10u64 << 30).div_ceil(256));

        // Snapshot-capable core: row-alias contribution is capped by max snapshot alias bytes
        // (align(row.maximum * unit) - align(execution * unit)), not a second full host_kv.
        let snap_core = split_plane_core(align, 2 << 20, 15, &[("kv", 2 << 20, 4096, false)]);
        let snap_budget = incoming_host_pt_budget_from_maps(&[(0, &empty_map)], &[snap_core], 5);
        // Max snapshot alias bytes = (15 - 5) * 2 MiB = 20 MiB; at 10 GiB host_kv, mapped = 10 GiB + 20 MiB.
        assert_eq!(
            snap_budget.pt_bytes(10 << 30),
            ((10u64 << 30) + (20u64 << 20)).div_ceil(256)
        );
        // At tiny host_kv (8 MiB < 20 MiB), row alias is bounded by host_kv (8 MiB + 8 MiB = 16 MiB).
        assert_eq!(snap_budget.pt_bytes(8 << 20), (16u64 << 20).div_ceil(256));
    }

    #[test]
    fn pinned_tokens_kv_floor_preserves_pinned_vram_over_device_pool_surplus() {
        // Concrete pooled + pinned scenario:
        // 24 GiB post-weights VRAM, DEVICE_POOL (0..64 GiB), page_tokens = page_width = 64,
        // active = 1, width = 1 (execution = 2 rows, 2 MiB/row -> 4 MiB), minimum_pages = 128,
        // kv_index = 1 MiB/page (pin_in_device = true), kv_latent = 2 MiB/page (unpinned),
        // --kv-cache-extend 524288 (8192 pages).
        let align = 2usize << 20;
        let max_pages = 16_384u64;
        let target_tokens = NonZeroU64::new(524_288).unwrap();
        let target_pages = 8_192u64;
        let minimum_pages = 128u64;
        let execution = 2u64;
        let vram = 24u64 << 30;
        let core_mixed = split_plane_core(
            align,
            2 << 20,
            64,
            &[
                ("kv_index", 1 << 20, max_pages, true),
                ("kv_latent", 2 << 20, max_pages, false),
            ],
        );
        let cores = [core_mixed];
        let pt_budget = HostPtBudget::uniform(1);
        let floor = pinned_tokens_kv_floor(
            &cores,
            KvCacheExtend::Tokens(target_tokens),
            true,
            execution,
            minimum_pages,
            64,
            max_pages,
            None,
            &pt_budget,
            |_, _| Some(0),
        )
        .unwrap();

        let expected_pinned_dev =
            device_tier_kv_bytes(&cores[0], minimum_pages, target_pages).unwrap();
        let expected_host = host_tier_kv_bytes(&cores[0], minimum_pages, target_pages).unwrap();
        let expected_floor = row_backing_bytes(&cores[0], execution).unwrap()
            + expected_pinned_dev
            + pt_budget.pt_bytes(expected_host);
        assert_eq!(floor, vec![expected_floor]);
        assert!(expected_floor > (8u64 << 30));

        // Pin-blind L0/preferred reserve at 131,072 tokens (2048 pages) would be ~6 GiB, which
        // previously let DEVICE_POOL take ~18 GiB and starved converge_host_kv_plan.
        let min_kv_reserve = row_backing_bytes(&cores[0], execution).unwrap()
            + bytes(&cores[0], 1, minimum_pages).unwrap();
        let pin_blind_preferred = row_backing_bytes(&cores[0], execution).unwrap()
            + bytes(&cores[0], 1, 2048).unwrap();
        assert!(pin_blind_preferred < expected_floor);

        // Passing floor[0] via preferred_cache (unclamped by surplus / 2) makes DEVICE_POOL yield
        // surplus VRAM so converge_host_kv_plan succeeds cleanly at all 8192 target pages.
        let chosen_pool = size_device_pool_step(
            vram,
            min_kv_reserve,
            pin_blind_preferred.max(floor[0]),
            0,
            32u64 << 30,
            0,
            64u64 << 30,
            align as u64,
            None,
        )
        .unwrap();
        let post_pool_avail = vram - chosen_pool;
        assert!(post_pool_avail >= floor[0]);

        let (init_rows, init_dev, _) =
            capacities(&cores, &[post_pool_avail], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let plan = converge_unreplicated(
            &cores,
            &[post_pool_avail],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(target_tokens),
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 64u64 << 30,
                local_ranks: 1,
                host_pt_budget: pt_budget.clone(),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(plan.device_pages + plan.host_pages, target_pages);
        assert!(plan.device_pages >= minimum_pages);

        // When min_pool + pinned_tokens_floor > vram (while min_pool + min_kv_reserve <= vram),
        // size_device_pool_step still satisfies min_pool cleanly and converge_host_kv_plan emits
        // the canonical pinned-VRAM error.
        let high_min_pool = 18u64 << 30;
        let chosen_min = size_device_pool_step(
            vram,
            min_kv_reserve,
            pin_blind_preferred.max(floor[0]),
            0,
            32u64 << 30,
            high_min_pool,
            64u64 << 30,
            align as u64,
            None,
        )
        .unwrap();
        assert_eq!(chosen_min, high_min_pool);
        let tight_avail = vram - chosen_min;
        let (tight_rows, tight_dev, _) =
            capacities(&cores, &[tight_avail], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let err = converge_unreplicated(
            &cores,
            &[tight_avail],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(target_tokens),
                initial_device_pages: tight_dev,
                initial_rows: tight_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 64u64 << 30,
                local_ranks: 1,
                host_pt_budget: pt_budget.clone(),
                host_vmm_supported: true,
            },
            |_, _| Some(0),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("pinned KV planes"),
            "unexpected error: {err}"
        );

        // All-pinned pooled core with Tokens target reserves full target_pages in VRAM so
        // capacities() meets target_pages and converge_host_kv_plan succeeds with 0 host pages.
        let core_all_pinned = split_plane_core(
            align,
            2 << 20,
            64,
            &[("kv_all_pin", 1 << 20, max_pages, true)],
        );
        let all_pin_floor = pinned_tokens_kv_floor(
            &[core_all_pinned],
            KvCacheExtend::Tokens(target_tokens),
            true,
            execution,
            minimum_pages,
            64,
            max_pages,
            None,
            &pt_budget,
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(all_pin_floor, vec![(4u64 << 20) + (8u64 << 30)]);

        // Off / Auto / Ram leave pinned_tokens_kv_floor at 0 (no behavior change).
        let auto_floor = pinned_tokens_kv_floor(
            &cores,
            KvCacheExtend::Auto,
            true,
            execution,
            minimum_pages,
            64,
            max_pages,
            None,
            &pt_budget,
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(auto_floor, vec![0]);
    }

    #[test]
    fn automatic_concurrency_gate_steps_down_for_pinned_extend_tokens() {
        let align = 2usize << 20;
        let max_pages = 8192u64;
        // Scenario: max_active=4, page_width=64, state_row=64 MiB, kv_index=2 MiB/page pinned,
        // kv_latent=8 MiB/page spillable, available=12 GiB, host_ram=200 GiB,
        // --kv-cache-extend 262144 (4096 pages = 8 GiB pinned).
        let core = split_plane_core(
            align,
            64 << 20,
            64,
            &[
                ("kv_index", 2 << 20, max_pages, true),
                ("kv_latent", 8 << 20, max_pages, false),
            ],
        );
        let cores = [core];
        let available = [12u64 << 30];
        let target_tokens = NonZeroU64::new(262_144).unwrap();
        let pt_budget = HostPtBudget::uniform(0);

        // At slots=4 (execution_rows=5, minimum_pages=512), pin-blind bytes(1, 512) + rows = 5.31 GiB
        // <= 12 GiB, but pinned(4096)=8 GiB + spillable(512)=4 GiB + rows=0.31 GiB = 12.31 GiB > 12 GiB.
        // The automatic gate must return false so size_caches steps down before mapping pools.
        let fits_4 = candidate_fits_unreplicated(
            &cores,
            &available,
            AutomaticConcurrencyFitRequest {
                execution_rows: 5,
                pages: 512,
                minimum_pages: 512,
                extend: KvCacheExtend::Tokens(target_tokens),
                zero_kv: false,
                host_vmm_supported: true,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                host_ram_available: 200u64 << 30,
                local_ranks: 1,
                host_pt_budget: &pt_budget,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert!(!fits_4, "slots=4 must decline so automatic concurrency steps down");

        // At slots=3 (execution_rows=4, minimum_pages=384), pinned(4096)=8 GiB + spillable(384)=3 GiB
        // + rows=0.25 GiB = 11.25 GiB <= 12 GiB, so slots=3 fits cleanly.
        let fits_3 = candidate_fits_unreplicated(
            &cores,
            &available,
            AutomaticConcurrencyFitRequest {
                execution_rows: 4,
                pages: 384,
                minimum_pages: 384,
                extend: KvCacheExtend::Tokens(target_tokens),
                zero_kv: false,
                host_vmm_supported: true,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                host_ram_available: 200u64 << 30,
                local_ranks: 1,
                host_pt_budget: &pt_budget,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert!(fits_3, "slots=3 must fit in 12 GiB VRAM + 200 GiB host RAM");

        // Insufficient host RAM for the spilled host tier must also return false.
        let fits_low_host = candidate_fits_unreplicated(
            &cores,
            &available,
            AutomaticConcurrencyFitRequest {
                execution_rows: 4,
                pages: 384,
                minimum_pages: 384,
                extend: KvCacheExtend::Tokens(target_tokens),
                zero_kv: false,
                host_vmm_supported: true,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                host_ram_available: 4u64 << 30,
                local_ranks: 1,
                host_pt_budget: &pt_budget,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert!(!fits_low_host, "insufficient host RAM must decline candidate");
    }

    #[test]
    fn automatic_concurrency_gate_steps_down_for_all_pinned_extend_tokens() {
        let align = 2usize << 20;
        let max_pages = 8192u64;
        // All-pinned core: state_row=256 MiB, kv_all=2 MiB/page pinned, available=9 GiB,
        // --kv-cache-extend 262144 (4096 pages = 8 GiB).
        // slots=4 (execution_rows=5 -> 1.25 GiB rows + 8 GiB KV = 9.25 GiB > 9 GiB) must decline;
        // slots=1 (execution_rows=2 -> 0.50 GiB rows + 8 GiB KV = 8.50 GiB <= 9 GiB) must fit.
        let core = split_plane_core(
            align,
            256 << 20,
            64,
            &[("kv_all_pinned", 2 << 20, max_pages, true)],
        );
        let cores = [core];
        let available = [9u64 << 30];
        let target_tokens = NonZeroU64::new(262_144).unwrap();
        let pt_budget = HostPtBudget::uniform(0);

        let fits_4 = candidate_fits_unreplicated(
            &cores,
            &available,
            AutomaticConcurrencyFitRequest {
                execution_rows: 5,
                pages: 512,
                minimum_pages: 512,
                extend: KvCacheExtend::Tokens(target_tokens),
                zero_kv: false,
                host_vmm_supported: true,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                host_ram_available: 64u64 << 30,
                local_ranks: 1,
                host_pt_budget: &pt_budget,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert!(!fits_4, "all-pinned slots=4 exceeding VRAM at extend_pages must decline");

        let fits_1 = candidate_fits_unreplicated(
            &cores,
            &available,
            AutomaticConcurrencyFitRequest {
                execution_rows: 2,
                pages: 128,
                minimum_pages: 128,
                extend: KvCacheExtend::Tokens(target_tokens),
                zero_kv: false,
                host_vmm_supported: true,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                host_ram_available: 64u64 << 30,
                local_ranks: 1,
                host_pt_budget: &pt_budget,
            },
            |_, _| Some(0),
        )
        .unwrap();
        assert!(fits_1, "all-pinned slots=1 fitting VRAM at extend_pages must accept");
    }

    #[test]
    fn converge_host_kv_plan_does_not_blame_pinned_vram_when_capture_reserve_causes_cutoff() {
        let align = 2usize << 20;
        let max_pages = 4096u64;
        // Tiny pinned plane (4 KiB/page -> 2 MiB granule up to 512 pages, 0 extra bytes at 300)
        // plus spillable plane (1 MiB/page), where capture_reserve cuts off growth at 300 pages.
        let core_ref = split_plane_core(
            align,
            2 << 20,
            64,
            &[
                ("tiny_pin", 4 << 10, max_pages, true),
                ("spill", 1 << 20, max_pages, false),
            ],
        );
        let budget = 256u64 << 20;
        let (init_rows, init_dev, _) =
            capacities(&[core_ref], &[budget], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let core_ref = split_plane_core(
            align,
            2 << 20,
            64,
            &[
                ("tiny_pin", 4 << 10, max_pages, true),
                ("spill", 1 << 20, max_pages, false),
            ],
        );
        let plan = converge_unreplicated(
            &[core_ref],
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Ram,
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, pages| if pages <= 300 { Some(0) } else { None },
        )
        .unwrap();
        assert_eq!(plan.device_pages + plan.host_pages, 300);
        assert_ne!(plan.limiting, Some("pinned device KV VRAM"));
    }

    #[test]
    fn converge_host_kv_plan_reports_capture_reserve_overflow_when_minimum_is_nonzero() {
        let align = 2usize << 20;
        let max_pages = 4096u64;
        let core_ref = split_plane_core(
            align,
            2 << 20,
            64,
            &[
                ("tiny_pin", 4 << 10, max_pages, true),
                ("spill", 1 << 20, max_pages, false),
            ],
        );
        let budget = 256u64 << 20;
        let (init_rows, init_dev, _) =
            capacities(&[core_ref], &[budget], 1, 1, 64, None, |_, _| Some(1 << 20)).unwrap();
        let core_ref = split_plane_core(
            align,
            2 << 20,
            64,
            &[
                ("tiny_pin", 4 << 10, max_pages, true),
                ("spill", 1 << 20, max_pages, false),
            ],
        );
        let err = converge_unreplicated(
            &[core_ref],
            &[budget],
            HostKvPlanRequest {
                extend: KvCacheExtend::Tokens(std::num::NonZeroU64::new(512 * 64).unwrap()),
                initial_device_pages: init_dev,
                initial_rows: init_rows,
                active: 1,
                width: 1,
                page_tokens: 64,
                page_width: 64,
                virtual_pages: max_pages,
                ceiling: None,
                auto_floor_pages: 0,
                host_ram_available: 16 << 30,
                local_ranks: 1,
                host_pt_budget: HostPtBudget::uniform(1),
                host_vmm_supported: true,
            },
            |_, pages| if pages <= 300 { Some(1 << 20) } else { None },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("+ capture reserve overflow"),
            "expected capture reserve overflow detail, got: {err}"
        );
        assert!(
            !err.contains("17592186044416 MiB"),
            "unexpected u64::MAX subtraction artifact in error: {err}"
        );
    }

    #[test]
    fn nvenc_video_contract_reserves_transient_vram_headroom() {
        let base_contract = crate::model::testing::metadata();
        let config = serde_json::json!({
            "reserve_bytes": 64u64 << 20,
        });
        assert_eq!(
            headroom(&config, Some(&base_contract)).unwrap(),
            (64 << 20) + HEADROOM_BYTES
        );

        let mut video_contract = base_contract;
        video_contract.graphs.push(crate::model::contract::GraphContract {
            graph: "decode_video".into(),
            kind: crate::model::contract::GraphOperation::DiffusionDecode,
            inputs: vec![],
            state: vec![],
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
            outputs: vec![crate::model::contract::OutputBinding {
                buffer: "video_nv12".into(),
                kind: crate::model::contract::OutputKind::VideoNv12U8,
                rate_hz: 24,
                default_variant: true,
            }],
        });
        assert_eq!(
            headroom(&config, Some(&video_contract)).unwrap(),
            (64 << 20) + HEADROOM_BYTES + NVENC_TRANSIENT_HEADROOM_BYTES
        );
    }

    #[test]
    fn post_pool_vram_estimate_accounts_for_device_pool_growth_on_long_context_cores() {
        use super::super::policy::{
            DiscreteHostMemoryRequest, EmbeddingProfile, discrete_auto_kv_floor_pages,
            plan_discrete_host_memory,
        };
        use super::super::protobuf::wire::{AsyncTransfer, Execution};

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let page_tokens = 64u64;
        let context = 262_144u64; // 256K context (> DEFAULT_KV_TARGET = 128K)
        let active = 4u64;
        let extent = 16_384u64;

        // Core with 4 MiB/page KV (128K = 2048 pages = 8 GiB, 256K = 4096 pages = 16 GiB),
        // a DEVICE_POOL with min=4 GiB and max=60 GiB, and a 40 GiB HOST_POOL async transfer.
        let make_pooled_core = |max_pool_gib: u64| {
            let mut c = core(16 * mib, 4 * mib, extent);
            c.allocations.push(Allocation {
                name: "device_pool".into(),
                memory: Memory::Device,
                address: Some(0x8900_0000_0000),
                nbytes: 0,
                alignment: 2 << 20,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                sizing: Some(Sizing {
                    capacity: 2,
                    unit_bytes: 2 * mib,
                    minimum: (4 * gib) / (2 * mib),
                    maximum: (max_pool_gib * gib) / (2 * mib),
                    pin_in_device: false,
                }),
            });
            c.execution = Some(Execution {
                async_transfers: vec![AsyncTransfer {
                    name: "extents".into(),
                    device_pool: "device_pool".into(),
                    completion_slots: 64,
                    ring_capacity: 64,
                    alignment: 4096,
                    max_host_pool_bytes: 40 * gib,
                    ..Default::default()
                }],
                ..Default::default()
            });
            c
        };

        let options = LoadOptions::default();
        let floor = discrete_auto_kv_floor_pages(context, page_tokens, 0, active, None, extent);
        assert_eq!(floor, 4_096); // 256K / 64

        // Case 1: 40 GiB free VRAM with max_pool=60 GiB. Pre-pool VRAM minus min_pool (36 GiB)
        // looks far above 16 GiB (256K KV), but DEVICE_POOL grows down to preferred_kv_tokens (128K = 8 GiB).
        // `estimate_post_pool_vram_kv_pages` must report ~2048 pages (< 4096 floor), causing
        // `plan_discrete_host_memory` to reserve 8 GiB of host RAM ahead of HOST_POOL & embeddings.
        let large_pool_core = make_pooled_core(60);
        let post_pool_tight = estimate_post_pool_vram_kv_pages(
            std::slice::from_ref(&large_pool_core),
            &[40 * gib],
            &[96 * gib],
            &[false],
            active,
            1,
            page_tokens,
            page_tokens,
            512,
            None,
            64 * gib,
            128 * gib,
            &options,
        )
        .unwrap();
        assert!(
            post_pool_tight < floor,
            "DEVICE_POOL growth down to 128K must drop post-pool KV ({post_pool_tight}) below 256K floor ({floor})"
        );
        let plan_tight = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 64 * gib,
            host_ram_total: 128 * gib,
            apply_host_reserve: false,
            wddm_non_local_budget: None,
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: post_pool_tight,
            kv_max_pages: extent,
            page_width: page_tokens,
            kv_floor_pages: floor,
            spillable_bytes_per_page_per_rank: spillable_kv_bytes_per_page(std::slice::from_ref(
                &large_pool_core,
            )),
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: async_transfer_host_wanted_bytes(
                std::slice::from_ref(&large_pool_core),
                &[false],
                64 * gib,
                128 * gib,
                None,
            ),
            embedding: EmbeddingProfile::default(),
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(plan_tight.kv_extend_active);
        assert!(plan_tight.kv_extend_host_bytes >= 7 * gib);
        assert_eq!(
            plan_tight.async_host_pool_budget_bytes,
            (64 * gib) - plan_tight.kv_extend_host_bytes
        );

        // Case 2: 40 GiB free VRAM with max_pool=16 GiB leaves ~23 GiB (> 16 GiB 256K floor) in VRAM.
        // Guarded Auto must stay inactive with zero host reservation, leaving 100% of host RAM for HOST_POOL.
        let small_pool_core = make_pooled_core(16);
        let post_pool_ample = estimate_post_pool_vram_kv_pages(
            std::slice::from_ref(&small_pool_core),
            &[40 * gib],
            &[96 * gib],
            &[false],
            active,
            1,
            page_tokens,
            page_tokens,
            512,
            None,
            64 * gib,
            128 * gib,
            &options,
        )
        .unwrap();
        assert!(
            post_pool_ample >= floor,
            "capped DEVICE_POOL must leave post-pool KV ({post_pool_ample}) >= 256K floor ({floor})"
        );
        let plan_ample = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 64 * gib,
            host_ram_total: 128 * gib,
            apply_host_reserve: false,
            wddm_non_local_budget: None,
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: post_pool_ample,
            kv_max_pages: extent,
            page_width: page_tokens,
            kv_floor_pages: floor,
            spillable_bytes_per_page_per_rank: spillable_kv_bytes_per_page(std::slice::from_ref(
                &small_pool_core,
            )),
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 40 * gib,
            embedding: EmbeddingProfile::default(),
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(!plan_ample.kv_extend_active);
        assert_eq!(plan_ample.kv_extend_host_bytes, 0);
        assert_eq!(plan_ample.async_host_pool_budget_bytes, 64 * gib);
    }

    #[test]
    fn dcp3_superpage_384_geometry_and_context_limits() {
        use super::super::policy::{ResolvedKvLimit, resolve_kv_cache_limit};

        // DCP=3 superpage geometry: 3 ranks * 128 local page tokens = 384 logical page tokens.
        let physical_page_tokens = 128u64;
        let logical_page_tokens = 384u64;
        let active = 16u64;
        let draft_offset = 1u64;

        for (context, expected_seq_pages, expected_ctx_max) in [
            (261_888u64, 682u64, 698u64),
            (1_048_320u64, 2_730u64, 2_746u64),
        ] {
            let ctx_nz = std::num::NonZeroU64::new(context).unwrap();
            assert_eq!(
                max_sequence_pages(ctx_nz, logical_page_tokens as usize)
                    .unwrap()
                    .get(),
                expected_seq_pages
            );

            // Policy resolves the 8,192-token/slot minimum floor in 384-token logical superpages:
            // 16 * ceil(8192 / 384) = 16 * 22 = 352 logical pages.
            assert_eq!(
                resolve_kv_cache_limit(
                    KvCacheLimit::Memory,
                    false,
                    false,
                    context,
                    active,
                    logical_page_tokens,
                    draft_offset,
                )
                .unwrap(),
                ResolvedKvLimit::Uncapped { minimum_pages: 352 }
            );

            // Page ceiling uses logical_page_tokens=384 superpages.
            let ceiling_mem = page_ceiling_for_draft(
                KvCacheLimit::Memory,
                false,
                context,
                active,
                logical_page_tokens,
                draft_offset,
            )
            .unwrap();
            assert!(ceiling_mem.is_none());
            let ceiling_ctx = page_ceiling_for_draft(
                KvCacheLimit::Context,
                false,
                context,
                active,
                logical_page_tokens,
                draft_offset,
            )
            .unwrap()
            .unwrap();
            assert_eq!(ceiling_ctx.maximum, expected_ctx_max);

            // Online L0 reserve uses logical_page_tokens=384 for full logical context + draft:
            // act=1 -> expected_seq_pages + 1 (683 / 2_731); with an explicit Context ceiling,
            // act=16 resolves cleanly to expected_ctx_max (698 / 2_746).
            let reserved_act1 = online_l0_reserve_pages(OnlineL0Reserve {
                extend: KvCacheExtend::Auto,
                eligible: true,
                context,
                active: 1,
                physical_page_tokens,
                logical_page_tokens,
                draft_page_offset: draft_offset,
                virtual_pages: expected_seq_pages * 4,
                ceiling: None,
            })
            .unwrap();
            assert_eq!(reserved_act1, expected_seq_pages + draft_offset);

            let reserved_with_ceiling = online_l0_reserve_pages(OnlineL0Reserve {
                extend: KvCacheExtend::Auto,
                eligible: true,
                context,
                active,
                physical_page_tokens,
                logical_page_tokens,
                draft_page_offset: draft_offset,
                virtual_pages: expected_seq_pages * 4,
                ceiling: Some(ceiling_ctx),
            })
            .unwrap();
            assert_eq!(reserved_with_ceiling, expected_ctx_max);

            // Tight virtual_pages clamps the logical context reserve cleanly.
            let tight_cap = expected_seq_pages / 2;
            let reserved_clamped = online_l0_reserve_pages(OnlineL0Reserve {
                extend: KvCacheExtend::Auto,
                eligible: true,
                context,
                active: 1,
                physical_page_tokens,
                logical_page_tokens,
                draft_page_offset: draft_offset,
                virtual_pages: tight_cap,
                ceiling: None,
            })
            .unwrap();
            assert_eq!(reserved_clamped, tight_cap);

            // KvCacheExtend::Off falls back to the ceiling minimum rather than reserving full context.
            let reserved_off = online_l0_reserve_pages(OnlineL0Reserve {
                extend: KvCacheExtend::Off,
                eligible: true,
                context,
                active,
                physical_page_tokens,
                logical_page_tokens,
                draft_page_offset: draft_offset,
                virtual_pages: expected_seq_pages * 4,
                ceiling: Some(ceiling_ctx),
            })
            .unwrap();
            assert_eq!(reserved_off, ceiling_ctx.minimum);
        }

        // At 1_048_320 context with active=16 and uncapped ceiling=None, logical context reserve
        // governs directly at 2_730 + 16 = 2_746 logical superpages.
        let reserved_1m_act16 = online_l0_reserve_pages(OnlineL0Reserve {
            extend: KvCacheExtend::Auto,
            eligible: true,
            context: 1_048_320,
            active,
            physical_page_tokens,
            logical_page_tokens,
            draft_page_offset: draft_offset,
            virtual_pages: 2_730 * 4,
            ceiling: None,
        })
        .unwrap();
        assert_eq!(reserved_1m_act16, 2_746);
    }

    #[test]
    fn converge_host_kv_plan_charges_1x_host_ram_for_unaliased_replicated_kv_and_accounts_for_snapshot_aliases() {
        let align = 2usize << 20;
        let make_core = |max_rows: u64| {
            let mut p = core(4 << 20, 1 << 20, 2048);
            for alloc in &mut p.allocations {
                alloc.alignment = align;
                if let Some(sizing) = alloc.sizing.as_mut() {
                    if sizing.capacity == 0 {
                        sizing.maximum = max_rows;
                    } else if sizing.capacity == 1 {
                        sizing.maximum = 2048;
                    }
                }
            }
            p
        };

        let active = 1u64;
        let width = 3u64;
        let page_tokens = 128u64;
        let page_width = 128u64;
        let device_pages = 128u64;
        let host_ram = 512u64 << 20;
        let vram_budget = [16u64 << 30];

        let mut replicated = std::collections::HashSet::new();
        replicated.insert("kv".to_owned());

        // Zero cached snapshot rows (`max_rows == execution == 4`):
        // 100% of host KV chunks are unaliased -> exact 4.0x host pages on TP4 (512 vs 128).
        let cores_no_snap = [make_core(4)];
        let req_no_snap = |extend| HostKvPlanRequest {
            extend,
            initial_device_pages: device_pages,
            initial_rows: 4,
            active,
            width,
            page_tokens,
            page_width,
            virtual_pages: 2048,
            ceiling: None,
            auto_floor_pages: 384,
            host_ram_available: host_ram,
            local_ranks: 4,
            host_pt_budget: HostPtBudget::uniform(1),
            host_vmm_supported: true,
        };
        let non_rep = converge_unreplicated(
            &cores_no_snap,
            &vram_budget,
            req_no_snap(KvCacheExtend::Ram),
            |_, _| Some(0),
        )
        .unwrap();
        let rep = converge_host_kv_plan(
            &cores_no_snap,
            &vram_budget,
            &replicated,
            req_no_snap(KvCacheExtend::Ram),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(non_rep.host_pages, 128);
        assert_eq!(non_rep.cluster_host_bytes, 512 << 20);
        assert_eq!(rep.host_pages, 512);
        assert_eq!(rep.host_pages, non_rep.host_pages * 4);
        assert_eq!(rep.host_bytes_per_rank, 512 << 20);
        assert_eq!(rep.cluster_host_bytes, 512 << 20);

        let auto_non_rep = converge_unreplicated(
            &cores_no_snap,
            &vram_budget,
            req_no_snap(KvCacheExtend::Auto),
            |_, _| Some(0),
        )
        .unwrap();
        let auto_rep = converge_host_kv_plan(
            &cores_no_snap,
            &vram_budget,
            &replicated,
            req_no_snap(KvCacheExtend::Auto),
            |_, _| Some(0),
        )
        .unwrap();
        // Private pages exhaust RAM first. Shared pages stop at the 384-page Auto floor.
        assert_eq!(auto_non_rep.host_pages, 128);
        assert_eq!(auto_rep.host_pages, 256);
        assert_eq!(auto_rep.cluster_host_bytes, 256 << 20);

        // 4 cached snapshot rows (`max_rows == 8`, 4 MiB/row = 16 MiB borrowed from top of host
        // tier per rank): those 16 MiB remain per-rank writable (64 MiB across TP4).
        // Under 512 MiB host RAM: 448 MiB shared + 4*16 MiB aliased = 464 host pages.
        // Requesting 512 host pages (640 total pages) requires 496 + 64 = 560 MiB.
        let cores_with_snap = [make_core(8)];
        let req_with_snap = |extend, ram| HostKvPlanRequest {
            extend,
            initial_device_pages: device_pages,
            initial_rows: 8,
            active,
            width,
            page_tokens,
            page_width,
            virtual_pages: 2048,
            ceiling: None,
            auto_floor_pages: 0,
            host_ram_available: ram,
            local_ranks: 4,
            host_pt_budget: HostPtBudget::uniform(1),
            host_vmm_supported: true,
        };
        let snap_512 = converge_host_kv_plan(
            &cores_with_snap,
            &vram_budget,
            &replicated,
            req_with_snap(KvCacheExtend::Ram, 512 << 20),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(snap_512.host_pages, 464);
        assert_eq!(snap_512.cluster_host_bytes, 512 << 20);

        let target_640_tokens = std::num::NonZeroU64::new(640 * page_width).unwrap();
        assert!(
            converge_host_kv_plan(
                &cores_with_snap,
                &vram_budget,
                &replicated,
                req_with_snap(KvCacheExtend::Tokens(target_640_tokens), 512 << 20),
                |_, _| Some(0),
            )
            .is_err()
        );
        let snap_560 = converge_host_kv_plan(
            &cores_with_snap,
            &vram_budget,
            &replicated,
            req_with_snap(KvCacheExtend::Tokens(target_640_tokens), 560 << 20),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(snap_560.host_pages, 512);
        assert_eq!(snap_560.cluster_host_bytes, 560 << 20);
    }

    #[test]
    fn replicated_kv_allocations_enforces_explicit_flag_cross_rank_symmetry_and_peer_bindings() {
        use crate::model::contract::{CacheContract, HistoryKind, HistoryRegion, StateView};
        use crate::model::PreparedContract;

        let make_core = |kv_unit: u64, mla_buf_name: &str, kv_pinned: bool| {
            let mut c = core(4 << 20, kv_unit, 1024);
            for a in &mut c.allocations {
                if a.name == "kv"
                    && let Some(s) = a.sizing.as_mut()
                {
                    s.pin_in_device = kv_pinned;
                }
            }
            c.allocations.push(Allocation {
                name: "kv_sharded".into(),
                nbytes: 0,
                alignment: 2 << 20,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x3000_0000_0000),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity: 1,
                    unit_bytes: 1 << 20,
                    minimum: 0,
                    maximum: 1024,
                    pin_in_device: false,
                }),
            });
            c.execution = Some(super::super::protobuf::wire::Execution {
                abi_version: 2,
                max_active: 4,
                input_frame_bytes: 4096,
                completion_token_capacity: 16,
                buffers: vec![
                    super::super::protobuf::wire::Buffer {
                        name: mla_buf_name.into(),
                        nbytes: 1 << 20,
                        dtype: "uint8".into(),
                        shape: vec![1, 1 << 20],
                        strides: vec![1 << 20, 1],
                        reference: Some(super::super::protobuf::wire::Reference {
                            allocation: "kv".into(),
                            offset: 0,
                        }),
                    },
                    super::super::protobuf::wire::Buffer {
                        name: "gqa_buf".into(),
                        nbytes: 1 << 20,
                        dtype: "uint8".into(),
                        shape: vec![1, 1 << 20],
                        strides: vec![1 << 20, 1],
                        reference: Some(super::super::protobuf::wire::Reference {
                            allocation: "kv_sharded".into(),
                            offset: 0,
                        }),
                    },
                ],
                graphs: vec![],
                tuning_graphs: vec![],
                persistent_workers: vec![],
                async_transfers: vec![],
                grammar_delivery: None,
            });
            c
        };

        let mut contract: PreparedContract = crate::model::testing::metadata();
        contract.cache = CacheContract {
            codec_layout: None,
            page_tokens: 128,
            regions: vec![
                HistoryRegion {
                    kind: HistoryKind::PagedLatent,
                    storage: StateView {
                        buffer: "mla_buf".into(),
                        offset: 0,
                        stride: 1 << 20,
                        nbytes: 1 << 20,
                    },
                    tokens_per_record: 128,
                    window_tokens: 0,
                    replicated: true,
                },
                HistoryRegion {
                    kind: HistoryKind::PagedKeyValue,
                    storage: StateView {
                        buffer: "gqa_buf".into(),
                        offset: 0,
                        stride: 1 << 20,
                        nbytes: 1 << 20,
                    },
                    tokens_per_record: 128,
                    window_tokens: 0,
                    replicated: false,
                },
            ],
            page_tables: vec![],
        };

        // Single rank returns empty (nothing to share).
        assert!(
            replicated_kv_allocations(&[make_core(1 << 20, "mla_buf", false)], &contract).is_empty()
        );

        // Symmetric 4-rank TP includes `kv` (`replicated == true`) and excludes `kv_sharded`.
        let tp4 = [
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
        ];
        let rep = replicated_kv_allocations(&tp4, &contract);
        assert!(rep.contains("kv"));
        assert!(!rep.contains("kv_sharded"));

        // Pinned-in-device KV plane has no host tier and is excluded.
        let pinned_tp4 = [
            make_core(1 << 20, "mla_buf", true),
            make_core(1 << 20, "mla_buf", true),
            make_core(1 << 20, "mla_buf", true),
            make_core(1 << 20, "mla_buf", true),
        ];
        assert!(replicated_kv_allocations(&pinned_tp4, &contract).is_empty());

        // Asymmetric unit size on rank 3 fails closed and excludes `kv`.
        let asym = [
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
            make_core(2 << 20, "mla_buf", false),
        ];
        assert!(replicated_kv_allocations(&asym, &contract).is_empty());

        // Peer rank binding a different/sharded buffer to `kv` fails closed even with identical sizing.
        let mismatched_peer_buf = [
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "gqa_buf", false),
        ];
        assert!(replicated_kv_allocations(&mismatched_peer_buf, &contract).is_empty());

        // Partial coverage (`nbytes < unit_bytes`) leaves uncovered rank-private bytes -> excluded.
        let mut partial_contract = contract.clone();
        partial_contract.cache.regions[0].storage.nbytes = 512 << 10;
        assert!(replicated_kv_allocations(&tp4, &partial_contract).is_empty());

        // An extra unlisted buffer sharing `kv` fails closed even if `mla_buf` is replicated.
        let mut extra_buf_tp4 = [
            make_core(1 << 20, "mla_buf", false),
            make_core(1 << 20, "mla_buf", false),
        ];
        for c in &mut extra_buf_tp4 {
            c.execution
                .as_mut()
                .unwrap()
                .buffers
                .push(super::super::protobuf::wire::Buffer {
                    name: "private_aux".into(),
                    nbytes: 1 << 20,
                    dtype: "uint8".into(),
                    shape: vec![1, 1 << 20],
                    strides: vec![1 << 20, 1],
                    reference: Some(super::super::protobuf::wire::Reference {
                        allocation: "kv".into(),
                        offset: 0,
                    }),
                });
        }
        assert!(replicated_kv_allocations(&extra_buf_tp4, &contract).is_empty());
    }

    #[test]
    fn automatic_concurrency_candidate_fits_uses_replicated_host_budget() {
        let rep: std::collections::HashSet<String> = ["kv".to_owned()].into_iter().collect();
        let make_core = || {
            let mut c = core(4 << 20, 1 << 20, 2048);
            for a in &mut c.allocations {
                if let Some(s) = a.sizing.as_mut()
                    && s.capacity == 0
                {
                    s.maximum = 4;
                }
            }
            c
        };
        let cores = [make_core(), make_core(), make_core(), make_core()];
        let available = [256 << 20; 4];
        let pt = HostPtBudget::uniform(0);
        // 512 total pages across TP4: ~256 device + ~256 host pages = 256 MiB replicated once
        // (vs 1,024 MiB unshared). With 384 MiB host RAM, unshared rejects while replicated fits.
        let make_req = || AutomaticConcurrencyFitRequest {
            execution_rows: 4,
            pages: 128,
            minimum_pages: 64,
            extend: KvCacheExtend::Tokens(std::num::NonZeroU64::new(512 * 128).unwrap()),
            zero_kv: false,
            host_vmm_supported: true,
            page_width: 128,
            virtual_pages: 2048,
            ceiling: None,
            host_ram_available: 384 << 20,
            local_ranks: 4,
            host_pt_budget: &pt,
        };
        assert!(!candidate_fits_unreplicated(&cores, &available, make_req(), |_, _| Some(0)).unwrap());
        assert!(
            automatic_concurrency_candidate_fits(
                &cores,
                &available,
                &rep,
                make_req(),
                |_, _| Some(0),
            )
            .unwrap()
        );
    }
}
