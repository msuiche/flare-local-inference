/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Observe memory before creating CUDA contexts, so occupied limits include driver setup.

use std::ffi::{CStr, CString, c_char, c_int};

use super::{NativeResources, driver::Driver, format::invalid, memory::MemorySnapshot};
use crate::Result;
use crate::nvml::{Device as NvmlDevice, Nvml};

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// Hardware attributes and memory snapshot observed for one CUDA device before context creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DeviceCapability {
    pub architecture: [i32; 2],
    pub integrated: bool,
    pub memory: MemorySnapshot,
    /// Multiprocessor count when queried through the CUDA driver; `None` on the pre-context NVML
    /// fast path where NVML does not expose SM count without initializing CUDA.
    #[serde(default)]
    pub multi_processor_count: Option<u32>,
}

fn nvml_error(operation: &str, status: c_int) -> crate::Error {
    invalid(format!(
        "occupied memory accounting: {operation} failed with NVML error {status}"
    ))
}

/// CUDA's cuMemGetInfo requires a context. NVML can observe discrete memory without one.
/// Its device is resolved by PCI address so CUDA visibility and NVML ordinals cannot disagree.
unsafe fn discrete_free(pci: &[c_char]) -> Result<u64> {
    let nvml = Nvml::load()
        .map_err(|e| invalid(format!("occupied memory limits require NVIDIA NVML: {e}")))?;
    // SAFETY: `pci` is NUL-terminated by `cuDeviceGetPCIBusId`.
    let bus_id = unsafe { CStr::from_ptr(pci.as_ptr()) };
    let handle = nvml
        .device_by_pci_bus_id(bus_id)
        .map_err(|code| nvml_error("nvmlDeviceGetHandleByPciBusId_v2", code))?;
    let memory = nvml
        .device_memory_info(handle)
        .map_err(|code| nvml_error("nvmlDeviceGetMemoryInfo", code))?;
    Ok(memory.free)
}

impl NativeResources {
    pub(super) unsafe fn memory_before_context(ordinal: i32) -> Result<MemorySnapshot> {
        Ok(unsafe { Self::device_capability_before_context_strict(ordinal, true)? }.memory)
    }

    /// Query compute capability, integrated-memory status, multiprocessor count, and current
    /// memory snapshot for CUDA device `ordinal` without creating a CUDA context.
    ///
    /// If NVML is unavailable on a discrete GPU, falls back to the device's total memory so
    /// pre-context capability selection remains usable outside NVML environments.
    pub fn device_capability_before_context(ordinal: i32) -> Result<DeviceCapability> {
        unsafe { Self::device_capability_before_context_strict(ordinal, false) }
    }

    /// Query [`DeviceCapability`] for each requested CUDA device ordinal, or for every visible
    /// CUDA device when `ordinals` is empty.
    ///
    /// Probes discrete GPUs through NVML first so pre-context deployment selection avoids calling
    /// `cuInit(0)` (which adds ~0.6-1.3 s and prematurely latches `CUDA_VISIBLE_DEVICES` before
    /// core-driven device selection completes). Falls back to CUDA driver queries for integrated
    /// GPUs, MIG slices, heterogeneous multi-GPU hosts under default `FASTEST_FIRST` ordering,
    /// or environments without NVML.
    pub fn visible_device_capabilities(ordinals: &[i32]) -> Result<Vec<DeviceCapability>> {
        if let Some(devices) = visible_device_capabilities_nvml(ordinals) {
            return Ok(devices);
        }
        let driver = Driver::load()?;
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let targets: Vec<i32> = if ordinals.is_empty() {
                let mut count = 0;
                driver.check("cuDeviceGetCount", (driver.device_count)(&mut count))?;
                (0..count).collect()
            } else {
                ordinals.to_vec()
            };
            targets
                .into_iter()
                .map(|ordinal| Self::device_capability_before_context_strict(ordinal, false))
                .collect()
        }
    }

    unsafe fn device_capability_before_context_strict(
        ordinal: i32,
        require_nvml: bool,
    ) -> Result<DeviceCapability> {
        let driver = Driver::load()?;
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let (mut device, mut integrated, mut major, mut minor, mut sms, mut total) =
                (0, 0, 0, 0, 0, 0usize);
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(&mut integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, device),
            )?;
            driver.check(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
                (driver.device_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
                (driver.device_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                (driver.device_attribute)(
                    &mut sms,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceTotalMem_v2",
                (driver.device_total_memory)(&mut total, device),
            )?;
            let free = if integrated == 0 {
                let mut pci = [0; 32];
                driver.check(
                    "cuDeviceGetPCIBusId",
                    (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                )?;
                match discrete_free(&pci) {
                    Ok(free) => free.min(total as u64),
                    Err(err) if require_nvml => return Err(err),
                    Err(_) => total as u64,
                }
            } else {
                #[cfg(unix)]
                {
                    let info =
                        std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                    super::memory::shared_available(&info, usize::MAX)? as u64
                }
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::SystemInformation::{
                        GlobalMemoryStatusEx, MEMORYSTATUSEX,
                    };
                    let mut status: MEMORYSTATUSEX = std::mem::zeroed();
                    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                    if GlobalMemoryStatusEx(&mut status) == 0 {
                        return Err(std::io::Error::last_os_error().to_string().into());
                    }
                    // Windows keeps the GPU carveout outside CPU-visible physical RAM.
                    let mut pci = [0; 32];
                    driver.check(
                        "cuDeviceGetPCIBusId",
                        (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                    )?;
                    let carveout = match discrete_free(&pci) {
                        Ok(free) => free,
                        Err(err) if require_nvml => return Err(err),
                        Err(_) => 0,
                    };
                    // Both remain bounded by the commit this process can obtain.
                    status
                        .ullAvailPhys
                        .saturating_add(carveout)
                        .min(total as u64)
                        .min(super::memory::commit_available()?)
                }
            };
            Ok(DeviceCapability {
                architecture: [major, minor],
                integrated: integrated != 0,
                memory: MemorySnapshot {
                    free,
                    total: total as u64,
                },
                multi_processor_count: Some(sms.max(0) as u32),
            })
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum VisibleEntry<'a> {
    Index(u32),
    Uuid(&'a str),
}

/// Parse `CUDA_VISIBLE_DEVICES` entries and slice by `ordinals` without touching CUDA.
///
/// Returns `Ok(entries)` for standard numeric indices or `GPU-...` UUIDs (including empty/hidden
/// masks), or `Err(())` for entries requiring CUDA driver resolution (such as `MIG-...`).
fn select_visible_entries<'a>(
    visible_env: Option<&'a str>,
    ordinals: &[i32],
    nvml_count: u32,
) -> std::result::Result<Vec<VisibleEntry<'a>>, ()> {
    if ordinals.iter().any(|&o| o < 0) {
        return Err(());
    }
    match visible_env {
        None => {
            if ordinals.is_empty() {
                Ok((0..nvml_count).map(VisibleEntry::Index).collect())
            } else {
                ordinals
                    .iter()
                    .map(|&ordinal| {
                        let index = u32::try_from(ordinal).map_err(|_| ())?;
                        if index < nvml_count {
                            Ok(VisibleEntry::Index(index))
                        } else {
                            Err(())
                        }
                    })
                    .collect()
            }
        }
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "-1" {
                return if ordinals.is_empty() {
                    Ok(Vec::new())
                } else {
                    Err(())
                };
            }
            let mut parsed = Vec::new();
            for token in trimmed.split(',') {
                let entry = token.trim();
                if entry.is_empty() {
                    return Err(());
                }
                if let Ok(index) = entry.parse::<u32>() {
                    parsed.push(VisibleEntry::Index(index));
                } else if entry.starts_with("GPU-") {
                    parsed.push(VisibleEntry::Uuid(entry));
                } else {
                    // Defer MIG identifiers, negative sentinels, or unknown syntax to CUDA.
                    return Err(());
                }
            }
            if ordinals.is_empty() {
                Ok(parsed)
            } else {
                ordinals
                    .iter()
                    .map(|&ordinal| {
                        let slot = usize::try_from(ordinal).map_err(|_| ())?;
                        match parsed.get(slot) {
                            Some(VisibleEntry::Index(i)) => Ok(VisibleEntry::Index(*i)),
                            Some(VisibleEntry::Uuid(u)) => Ok(VisibleEntry::Uuid(u)),
                            None => Err(()),
                        }
                    })
                    .collect()
            }
        }
    }
}

fn resolve_nvml_device(nvml: &Nvml, entry: VisibleEntry<'_>) -> Option<NvmlDevice> {
    match entry {
        VisibleEntry::Index(index) => nvml.device_by_index(index).ok(),
        VisibleEntry::Uuid(uuid) => {
            if uuid.len() == 40 {
                let c_uuid = CString::new(uuid).ok()?;
                return nvml.device_by_uuid(&c_uuid).ok();
            }
            let count = nvml.device_count().ok()?;
            let mut matched = None;
            for idx in 0..count {
                let dev = nvml.device_by_index(idx).ok()?;
                let full = nvml.device_uuid(dev).ok()?;
                if full.starts_with(uuid) {
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some(dev);
                }
            }
            matched
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmlDeviceIdentity {
    pub pci_location: (u32, u32, u32),
    pub pci_device_id: u32,
    pub pci_subsystem_id: u32,
    pub architecture: [i32; 2],
    pub total_memory: u64,
}

/// Return true when NVML device indices `0..devices.len()` are guaranteed to match CUDA device
/// ordinals under `device_order` (`CUDA_DEVICE_ORDER`).
///
/// Under `PCI_BUS_ID`, indices match whenever every device has a modern CUDA compute capability
/// (`>= 7.5`, so current drivers do not omit an older display GPU) and PCI locations are strictly
/// ascending. Under CUDA's default `FASTEST_FIRST` order, indices match only when every GPU on
/// the host also has identical PCI identity, compute capability, and total memory so CUDA breaks
/// ties by PCI bus order.
pub fn nvml_indices_match_cuda_order(
    devices: &[NvmlDeviceIdentity],
    device_order: Option<&str>,
) -> bool {
    if devices.len() <= 1 {
        return true;
    }
    if !devices
        .iter()
        .all(|dev| (dev.architecture[0], dev.architecture[1]) >= (7, 5))
    {
        return false;
    }
    if !devices
        .windows(2)
        .all(|pair| pair[0].pci_location < pair[1].pci_location)
    {
        return false;
    }
    if device_order.is_some_and(|v| v.trim() == "PCI_BUS_ID") {
        return true;
    }
    let first = devices[0];
    devices[1..].iter().all(|dev| {
        dev.pci_device_id == first.pci_device_id
            && dev.pci_subsystem_id == first.pci_subsystem_id
            && dev.architecture == first.architecture
            && dev.total_memory == first.total_memory
    })
}

fn nvml_device_capability(
    nvml: &Nvml,
    handle: NvmlDevice,
) -> Option<(NvmlDeviceIdentity, DeviceCapability)> {
    // Discrete GPUs expose PCI info and non-zero device memory via NVML; integrated GPUs
    // (such as Tegra/Grace) return NOT_SUPPORTED and fall back to the CUDA + meminfo path.
    let pci = nvml.device_pci_info(handle).ok()?;
    let (major, minor) = nvml.device_cuda_compute_capability(handle)?.ok()?;
    if major <= 0 || minor < 0 {
        return None;
    }
    let memory = nvml.device_memory_info(handle).ok()?;
    if memory.total == 0 {
        return None;
    }
    let identity = NvmlDeviceIdentity {
        pci_location: pci.pci_location(),
        pci_device_id: pci.device_id,
        pci_subsystem_id: pci.subsystem_id(),
        architecture: [major, minor],
        total_memory: memory.total,
    };
    let capability = DeviceCapability {
        architecture: [major, minor],
        integrated: false,
        memory: MemorySnapshot {
            free: memory.free.min(memory.total),
            total: memory.total,
        },
        multi_processor_count: None,
    };
    Some((identity, capability))
}

fn visible_device_capabilities_nvml(ordinals: &[i32]) -> Option<Vec<DeviceCapability>> {
    let nvml = Nvml::load().ok()?;
    let count = nvml.device_count().ok()?;
    let visible_env = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let entries = select_visible_entries(visible_env.as_deref(), ordinals, count).ok()?;
    if entries.is_empty() {
        return Some(Vec::new());
    }
    let uses_numeric_indices = entries
        .iter()
        .any(|entry| matches!(entry, VisibleEntry::Index(_)));
    if uses_numeric_indices && count > 1 {
        let mut identities = Vec::with_capacity(count as usize);
        let mut all_caps = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let handle = nvml.device_by_index(idx).ok()?;
            let (identity, cap) = nvml_device_capability(nvml, handle)?;
            identities.push(identity);
            all_caps.push(cap);
        }
        let device_order = std::env::var("CUDA_DEVICE_ORDER").ok();
        if !nvml_indices_match_cuda_order(&identities, device_order.as_deref()) {
            return None;
        }
        let mut capabilities = Vec::with_capacity(entries.len());
        for entry in entries {
            match entry {
                VisibleEntry::Index(idx) => {
                    capabilities.push(*all_caps.get(idx as usize)?);
                }
                VisibleEntry::Uuid(_) => {
                    let handle = resolve_nvml_device(nvml, entry)?;
                    capabilities.push(nvml_device_capability(nvml, handle)?.1);
                }
            }
        }
        return Some(capabilities);
    }
    let mut capabilities = Vec::with_capacity(entries.len());
    for entry in entries {
        let handle = resolve_nvml_device(nvml, entry)?;
        capabilities.push(nvml_device_capability(nvml, handle)?.1);
    }
    Some(capabilities)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_visible_entries_respects_env_and_ordinals() {
        assert_eq!(
            select_visible_entries(None, &[], 3),
            Ok(vec![
                VisibleEntry::Index(0),
                VisibleEntry::Index(1),
                VisibleEntry::Index(2),
            ])
        );
        assert_eq!(
            select_visible_entries(None, &[1], 3),
            Ok(vec![VisibleEntry::Index(1)])
        );
        assert_eq!(
            select_visible_entries(Some("4,7"), &[0], 16),
            Ok(vec![VisibleEntry::Index(4)])
        );
        assert_eq!(
            select_visible_entries(Some("GPU-1234, 2"), &[1, 0], 16),
            Ok(vec![VisibleEntry::Index(2), VisibleEntry::Uuid("GPU-1234")])
        );
        assert_eq!(select_visible_entries(Some(""), &[], 4), Ok(vec![]));
        assert_eq!(select_visible_entries(Some("-1"), &[], 4), Ok(vec![]));
        assert!(select_visible_entries(Some("MIG-GPU-1234/0/0"), &[], 4).is_err());
        assert!(select_visible_entries(Some("0"), &[1], 4).is_err());
        assert!(select_visible_entries(None, &[-1], 4).is_err());
    }

    #[test]
    fn nvml_order_gate_rejects_heterogeneous_hosts_under_fastest_first() {
        let sm120_a = NvmlDeviceIdentity {
            pci_location: (0, 5, 0),
            pci_device_id: 0x2bb4_10de,
            pci_subsystem_id: 0x204b_10de,
            architecture: [12, 0],
            total_memory: 96 << 30,
        };
        let sm120_b = NvmlDeviceIdentity {
            pci_location: (0, 6, 0),
            ..sm120_a
        };
        let sm103 = NvmlDeviceIdentity {
            pci_location: (0, 9, 0),
            pci_device_id: 0x2901_10de,
            pci_subsystem_id: 0x2000_10de,
            architecture: [10, 3],
            total_memory: 180 << 30,
        };
        let pascal_display = NvmlDeviceIdentity {
            pci_location: (0, 1, 0),
            pci_device_id: 0x1b80_10de,
            pci_subsystem_id: 0x119e_10de,
            architecture: [6, 1],
            total_memory: 8 << 30,
        };

        // Single GPU always matches regardless of device order.
        assert!(nvml_indices_match_cuda_order(&[sm120_a], None));
        // Homogeneous modern GPUs in ascending PCI order match under default FASTEST_FIRST.
        assert!(nvml_indices_match_cuda_order(&[sm120_a, sm120_b], None));
        assert!(nvml_indices_match_cuda_order(
            &[sm120_a, sm120_b],
            Some("FASTEST_FIRST")
        ));
        // Out-of-order PCI locations fall back to CUDA.
        assert!(!nvml_indices_match_cuda_order(&[sm120_b, sm120_a], None));
        // Heterogeneous SM120 + SM103 falls back under FASTEST_FIRST, succeeds under PCI_BUS_ID.
        assert!(!nvml_indices_match_cuda_order(&[sm120_a, sm103], None));
        assert!(nvml_indices_match_cuda_order(
            &[sm120_a, sm103],
            Some("PCI_BUS_ID")
        ));
        // Older pre-Turing display GPU falls back even under PCI_BUS_ID.
        assert!(!nvml_indices_match_cuda_order(
            &[pascal_display, sm120_a],
            Some("PCI_BUS_ID")
        ));
    }
}
