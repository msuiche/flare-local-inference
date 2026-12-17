/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hardware revision selection and desktop GPU inventory.

#[path = "hardware_monitor.rs"]
mod monitor;
pub use monitor::{HardwareMonitor, HardwareSnapshot};

use std::ffi::{CString, c_int};
use std::fmt::Write;

use flare_helios::nvml::{NOT_SUPPORTED as NVML_ERROR_NOT_SUPPORTED, Nvml};
use flare_helios::runtime_core::driver::Driver;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn platform(pci_id: u32) -> Option<&'static str> {
    // Single mapping table shared with core export naming.
    flare_helios::core::naming::platform_from_pci(pci_id)
}

fn platform_from_capability(major: u32, minor: u32) -> Option<&'static str> {
    flare_helios::core::naming::platform_from_capability(major, minor)
}

pub fn detect(count: usize) -> Result<&'static str> {
    if count == 0 {
        return detect_hub_plan(None).map(|plan| plan.platform);
    }
    let indices: Vec<_> = (0..count as i32).collect();
    detect_devices(&indices)
}

/// Return true when NVML indices `0..devices.len()` are guaranteed to match CUDA visible ordinals
/// without calling `cuInit(0)`.
fn nvml_topology_matches_cuda(
    nvml_total_count: u32,
    devices: &[GpuInfo],
    identities: &[Option<flare_helios::runtime_core::NvmlDeviceIdentity>],
    has_visibility_mask: bool,
    device_order: Option<&str>,
) -> bool {
    if has_visibility_mask || devices.len() != nvml_total_count as usize {
        return false;
    }
    if identities.len() != devices.len() || identities.iter().any(Option::is_none) {
        return false;
    }
    let concrete: Vec<_> = identities.iter().filter_map(|id| *id).collect();
    if !concrete
        .iter()
        .all(|dev| (dev.architecture[0], dev.architecture[1]) >= (7, 5))
    {
        return false;
    }
    flare_helios::runtime_core::nvml_indices_match_cuda_order(&concrete, device_order)
}

/// Build a pure [`flare_helios::runtime_core::policy::GpuTopology`] from NVML device records,
/// mapping each GPU to its exact CUDA visible ordinal when `cuda_order` is supplied.
fn build_visible_gpu_topology(
    devices: &[GpuInfo],
    cuda_order: Option<&[String]>,
    host_ram: flare_helios::runtime_core::MemorySnapshot,
    mut is_nvlink_pair: impl FnMut(u32, u32) -> bool,
) -> flare_helios::runtime_core::policy::GpuTopology {
    use flare_helios::runtime_core::policy::{GpuTopology, VisibleGpu};

    let mut visible: Vec<(u32, VisibleGpu)> = Vec::new();
    for (index, gpu) in devices.iter().enumerate() {
        let vis_ord = match cuda_order {
            None => index as i32,
            Some(cuda) => match cuda_ordinal(gpu, cuda) {
                Some(ord) => ord,
                None if devices.len() == 1 && cuda.len() == 1 && gpu.uuid.is_empty() => 0,
                None => continue,
            },
        };
        let Some([major, minor]) = gpu.architecture else {
            continue;
        };
        let platform_slug = gpu.platform.as_deref().and_then(|slug| {
            flare_helios::core::naming::PLATFORMS
                .iter()
                .copied()
                .find(|&p| p == slug)
        });
        // NVML exposes no integrated-device flag; unified-memory SoCs lack discrete NVML memory
        // totals (`total_memory_bytes.is_none()`), and isolated capability probes overlay CUDA's
        // authoritative `CU_DEVICE_ATTRIBUTE_INTEGRATED`.
        let integrated =
            gpu.total_memory_bytes.is_none() || platform_slug.is_some_and(|p| p == "gb10");
        let (total_bytes, free_bytes) = if integrated {
            (
                gpu.total_memory_bytes.unwrap_or(host_ram.total),
                gpu.free_memory_bytes.unwrap_or(host_ram.free),
            )
        } else {
            (
                gpu.total_memory_bytes.unwrap_or(0),
                gpu.free_memory_bytes.unwrap_or(0),
            )
        };
        visible.push((
            gpu.ordinal,
            VisibleGpu {
                ordinal: vis_ord,
                architecture: [major as i32, minor as i32],
                platform: platform_slug,
                integrated,
                total_bytes,
                free_bytes,
            },
        ));
    }
    visible.sort_by_key(|(_, g)| g.ordinal);

    let mut nvlink_pairs = Vec::new();
    for i in 0..visible.len() {
        for j in (i + 1)..visible.len() {
            if is_nvlink_pair(visible[i].0, visible[j].0) {
                nvlink_pairs.push((i, j));
            }
        }
    }

    GpuTopology {
        gpus: visible.into_iter().map(|(_, g)| g).collect(),
        nvlink_pairs,
    }
}

/// Build a pure [`flare_helios::runtime_core::policy::GpuTopology`] for GPUs visible under
/// `CUDA_VISIBLE_DEVICES` in CUDA visible ordinal order without creating a CUDA context.
pub fn visible_gpu_topology() -> Result<flare_helios::runtime_core::policy::GpuTopology> {
    let (nvml_total_count, devices, identities) = nvml_inventory_with_identities()?;
    let device_order = std::env::var("CUDA_DEVICE_ORDER").ok();
    let cuda = if nvml_topology_matches_cuda(
        nvml_total_count,
        &devices,
        &identities,
        has_visibility_mask(),
        device_order.as_deref(),
    ) {
        None
    } else {
        Some(cuda_uuids()?)
    };
    let nvml = Nvml::load().ok();
    let handles: std::collections::HashMap<u32, _> = nvml
        .as_ref()
        .map(|nvml| {
            devices
                .iter()
                .filter_map(|gpu| {
                    nvml.device_by_index(gpu.ordinal)
                        .ok()
                        .map(|handle| (gpu.ordinal, handle))
                })
                .collect()
        })
        .unwrap_or_default();
    let host_ram = flare_helios::runtime_core::host_ram_bytes().unwrap_or_default();
    Ok(build_visible_gpu_topology(
        &devices,
        cuda.as_deref(),
        host_ram,
        |nvml_a, nvml_b| {
            let (Some(nvml), Some(&a), Some(&b)) =
                (nvml.as_ref(), handles.get(&nvml_a), handles.get(&nvml_b))
            else {
                return false;
            };
            let fwd = nvml.device_p2p_status(a, b, flare_helios::nvml::P2P_CAPS_INDEX_NVLINK);
            let rev = nvml.device_p2p_status(b, a, flare_helios::nvml::P2P_CAPS_INDEX_NVLINK);
            fwd == Some(Ok(flare_helios::nvml::P2P_STATUS_OK))
                && rev == Some(Ok(flare_helios::nvml::P2P_STATUS_OK))
        },
    ))
}

/// Derive the Hugging Face platform slug, compatible GPU count, and `<platform>-tp<K>` fallbacks
/// through the pure serving policy engine (skipping incompatible display GPUs automatically).
pub fn detect_hub_plan(
    explicit_gpus: Option<&[i32]>,
) -> Result<flare_helios::runtime_core::policy::HubHardwarePlan> {
    let topology = visible_gpu_topology()?;
    flare_helios::runtime_core::policy::plan_hub_hardware(&topology.gpus, explicit_gpus)
        .map_err(Into::into)
}

pub fn detect_devices(indices: &[i32]) -> Result<&'static str> {
    let inherited = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = crate::environment::visibility(indices, inherited.as_deref())?;
    let nvml = Nvml::load().map_err(|error| {
        format!("cannot detect hardware without NVIDIA NVML: {error}; specify --revision")
    })?;
    let mut selected = None;
    for entry in visible.split(',') {
        let device = if let Ok(index) = entry.parse::<u32>() {
            nvml.device_by_index(index)
                .map_err(|code| nvml_error("nvmlDeviceGetHandleByIndex_v2", code))?
        } else if entry.len() == 40 {
            let uuid = CString::new(entry)?;
            nvml.device_by_uuid(&uuid)
                .map_err(|code| nvml_error("nvmlDeviceGetHandleByUUID", code))?
        } else {
            let total = nvml
                .device_count()
                .map_err(|code| nvml_error("nvmlDeviceGetCount_v2", code))?;
            let mut candidates = Vec::new();
            for index in 0..total {
                let candidate = nvml
                    .device_by_index(index)
                    .map_err(|code| nvml_error("nvmlDeviceGetHandleByIndex_v2", code))?;
                let uuid = nvml
                    .device_uuid(candidate)
                    .map_err(|code| nvml_error("nvmlDeviceGetUUID", code))?;
                candidates.push((uuid, candidate));
            }
            candidates[unique_uuid(entry, &candidates)?].1
        };
        let detected = match nvml.device_pci_info(device) {
            Err(NVML_ERROR_NOT_SUPPORTED) => {
                let capability = nvml
                    .device_cuda_compute_capability(device)
                    .and_then(|res| res.ok())
                    .and_then(|(major, minor)| {
                        (major > 0 && minor >= 0).then_some((major as u32, minor as u32))
                    });
                capability
                    .and_then(|(major, minor)| platform_from_capability(major, minor))
                    .ok_or_else(|| {
                        format!(
                            "GPU {entry} does not report a PCI ID and has unsupported compute capability; specify --revision"
                        )
                    })?
            }
            Err(code) => return Err(nvml_error("nvmlDeviceGetPciInfo_v3", code)),
            Ok(pci) => platform(pci.device_id).ok_or_else(|| {
                format!(
                    "GPU {entry} has unsupported PCI ID {:#010x}; specify --revision",
                    pci.device_id
                )
            })?,
        };
        if selected.is_some_and(|value| value != detected) {
            return Err(
                "selected GPUs span multiple platforms; select one platform or specify --revision"
                    .into(),
            );
        }
        selected = Some(detected);
    }
    selected.ok_or_else(|| "select at least one GPU or specify --revision".into())
}

/// Driver-reported GPU metadata; querying NVML creates no CUDA context.
#[derive(Clone, Debug, Default)]
pub struct GpuInfo {
    pub ordinal: u32,
    /// The index shown in desktop settings, which can differ from the CUDA ordinal.
    pub visible_ordinal: Option<u32>,
    pub name: String,
    pub uuid: String,
    pub total_memory_bytes: Option<u64>,
    pub free_memory_bytes: Option<u64>,
    pub architecture: Option<[u32; 2]>,
    pub platform: Option<String>,
}

/// Enumerate actual NVIDIA devices and their inherited visibility without changing process policy.
pub fn inventory() -> Result<Vec<GpuInfo>> {
    let mut devices = nvml_inventory()?;
    let cuda = if has_visibility_mask() {
        Some(cuda_uuids()?)
    } else {
        None
    };
    assign_visibility(&mut devices, cuda.as_deref());
    Ok(devices)
}

pub(crate) fn desktop_platform(index: i32) -> Result<String> {
    let devices = inventory()?;
    let gpu = selected_gpu(&devices, index)?;
    gpu.platform.clone().ok_or_else(|| {
        format!("No published platform is known for GPU {index} ({})", gpu.name).into()
    })
}

pub(crate) fn desktop_cuda_ordinal(index: i32) -> Result<i32> {
    let mut devices = nvml_inventory()?;
    let cuda = cuda_uuids()?;
    assign_visibility(&mut devices, has_visibility_mask().then_some(cuda.as_slice()));
    let gpu = selected_gpu(&devices, index)?;
    cuda_ordinal(gpu, &cuda).ok_or_else(|| {
        format!("{} is unavailable to CUDA. Choose a visible GPU in Settings.", gpu.name).into()
    })
}

fn has_visibility_mask() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()
}

fn selected_gpu(devices: &[GpuInfo], index: i32) -> Result<&GpuInfo> {
    devices
        .iter()
        .find(|gpu| gpu.visible_ordinal == Some(index as u32))
        .ok_or_else(|| {
            format!("Serving GPU {index} is unavailable. Choose a visible GPU in Settings.").into()
        })
}

fn cuda_ordinal(gpu: &GpuInfo, cuda: &[String]) -> Option<i32> {
    cuda.iter()
        .position(|uuid| uuid.eq_ignore_ascii_case(&gpu.uuid))
        .map(|ordinal| ordinal as i32)
}

fn cuda_uuids() -> Result<Vec<String>> {
    Ok(Driver::load()?
        .visible_device_uuids()?
        .iter()
        .map(|bytes| {
            let mut uuid = String::from("GPU-");
            for (index, byte) in bytes.iter().enumerate() {
                if matches!(index, 4 | 6 | 8 | 10) {
                    uuid.push('-');
                }
                write!(uuid, "{byte:02x}").expect("writing to a String cannot fail");
            }
            uuid
        })
        .collect())
}

fn nvml_inventory() -> Result<Vec<GpuInfo>> {
    nvml_inventory_with_identities().map(|(_, devices, _)| devices)
}

fn nvml_inventory_with_identities()
-> Result<(u32, Vec<GpuInfo>, Vec<Option<flare_helios::runtime_core::NvmlDeviceIdentity>>)> {
    let nvml =
        Nvml::load().map_err(|error| format!("NVIDIA device information is unavailable: {error}"))?;
    let count = nvml
        .device_count()
        .map_err(|code| format!("NVIDIA device enumeration failed with NVML error {code}"))?;
    let mut devices = Vec::new();
    let mut identities = Vec::new();
    for ordinal in 0..count {
        let device = nvml
            .device_by_index(ordinal)
            .map_err(|code| format!("Cannot query NVIDIA GPU {ordinal}: NVML error {code}"))?;
        let name = nvml
            .device_name(device)
            .unwrap_or_else(|_| format!("NVIDIA GPU {ordinal}"));
        let uuid = nvml.device_uuid(device).unwrap_or_default();
        let memory = nvml.device_memory_info(device).ok();
        let memory_known =
            memory.is_some_and(|info| info.total > 0 && info.total != u64::MAX);
        let architecture = nvml
            .device_cuda_compute_capability(device)
            .and_then(|res| res.ok())
            .and_then(|(major, minor)| {
                (major > 0 && minor >= 0).then_some([major as u32, minor as u32])
            });
        let pci = nvml.device_pci_info(device).ok();
        let platform = pci
            .as_ref()
            .and_then(|pci| platform(pci.device_id))
            .or_else(|| {
                architecture.and_then(|[major, minor]| platform_from_capability(major, minor))
            })
            .map(str::to_owned);
        // NVML also enumerates accelerators without CUDA capability or a supported GPU identity.
        if architecture.is_none() && platform.is_none() {
            continue;
        }
        let identity = match (pci, architecture, memory.filter(|_| memory_known)) {
            (Some(pci), Some([major, minor]), Some(mem)) => {
                Some(flare_helios::runtime_core::NvmlDeviceIdentity {
                    pci_location: pci.pci_location(),
                    pci_device_id: pci.device_id,
                    pci_subsystem_id: pci.subsystem_id(),
                    architecture: [major as i32, minor as i32],
                    total_memory: mem.total,
                })
            }
            _ => None,
        };
        devices.push(GpuInfo {
            ordinal,
            visible_ordinal: None,
            name,
            uuid,
            total_memory_bytes: memory.filter(|_| memory_known).map(|info| info.total),
            free_memory_bytes: memory
                .filter(|info| memory_known && info.free <= info.total)
                .map(|info| info.free),
            architecture,
            platform,
        });
        identities.push(identity);
    }
    Ok((count, devices, identities))
}

fn assign_visibility(devices: &mut [GpuInfo], cuda: Option<&[String]>) {
    for (index, gpu) in devices.iter_mut().enumerate() {
        // Preserve existing desktop selections in NVML order on unmasked hosts.
        gpu.visible_ordinal = match cuda {
            None => Some(index as u32),
            Some(visible) => cuda_ordinal(gpu, visible).map(|ordinal| ordinal as u32),
        };
    }
}

fn unique_uuid<T>(prefix: &str, candidates: &[(String, T)]) -> Result<usize> {
    let mut matches = candidates
        .iter()
        .enumerate()
        .filter(|(_, (uuid, _))| uuid.starts_with(prefix));
    match (matches.next(), matches.next()) {
        (Some((index, _)), None) => Ok(index),
        _ => {
            Err(format!("CUDA_VISIBLE_DEVICES entry {prefix} must identify exactly one GPU").into())
        }
    }
}

fn nvml_error(operation: &str, code: c_int) -> Box<dyn std::error::Error> {
    format!("hardware detection: {operation} failed with NVML error {code}; specify --revision")
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_selection_resolves_the_same_card_when_cuda_reorders_devices() {
        let mut devices = [
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-aaaa".into(),
                platform: Some("gb202".into()),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                platform: Some("gb300".into()),
                ..Default::default()
            },
        ];
        let cuda = ["GPU-bbbb".into(), "GPU-aaaa".into()];
        assign_visibility(&mut devices, None);
        let selected = selected_gpu(&devices, 1).unwrap();
        assert_eq!(selected.platform.as_deref(), Some("gb300"));
        assert_eq!(cuda_ordinal(selected, &cuda), Some(0));
        let selected = selected_gpu(&devices, 0).unwrap();
        assert_eq!(selected.platform.as_deref(), Some("gb202"));
        assert_eq!(cuda_ordinal(selected, &cuda), Some(1));
    }

    #[test]
    fn desktop_inventory_uses_cuda_visibility_when_a_mask_is_inherited() {
        let mut devices = [
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 3,
                uuid: "GPU-dddd".into(),
                ..Default::default()
            },
        ];
        let cuda = ["GPU-dddd".into()];
        assign_visibility(&mut devices, Some(&cuda));
        assert_eq!(selected_gpu(&devices, 0).unwrap().ordinal, 3);
        assert!(selected_gpu(&devices, 1).is_err());
        assert_eq!(cuda_ordinal(&devices[0], &cuda), None);

        assign_visibility(&mut devices, Some(&[]));
        assert!(selected_gpu(&devices, 0).is_err());
    }

    #[test]
    fn uuid_selection_requires_an_unambiguous_prefix() {
        let candidates = vec![
            ("GPU-abcdef01".into(), 0usize),
            ("GPU-abcdef02".into(), 1usize),
            ("GPU-12345678".into(), 2usize),
        ];
        assert_eq!(unique_uuid("GPU-abcdef01", &candidates).unwrap(), 0);
        assert_eq!(unique_uuid("GPU-123", &candidates).unwrap(), 2);
        assert!(unique_uuid("GPU-abcdef0", &candidates).is_err());
        assert!(unique_uuid("GPU-999", &candidates).is_err());
    }

    #[test]
    fn pci_ids_select_the_chip_without_matching_marketing_names() {
        assert_eq!(platform(0x2e1210de), Some("gb10"));
        assert_eq!(platform(0x2e0610de), Some("gb10"));
        assert_eq!(platform(0x2bb410de), Some("gb202"));
        assert_eq!(platform(0x2bb110de), Some("gb202"));
        assert_eq!(platform(0x2bb510de), Some("gb202"));
        assert_eq!(platform(0x2b8510de), Some("gb202"));
        assert_eq!(platform(0x31c210de), Some("gb300"));
        assert_eq!(platform(0x31c310de), Some("gb300"));
        assert_eq!(platform(0x26b110de), None);
        assert_eq!(platform(0x2bb41234), None);
    }

    #[test]
    fn visible_gpu_topology_uses_cuda_fastest_first_ordinals_on_heterogeneous_workstation() {
        use flare_helios::runtime_core::{
            MemorySnapshot, NvmlDeviceIdentity,
            policy::{DeploymentCandidate, select_deployment_and_gpus},
        };

        // NVML PCI_BUS_ID order: ordinal 0 is an older SM8.6 display card on PCI slot 1,
        // ordinal 1 is an SM12.0 compute card on PCI slot 2.
        let devices = vec![
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-sm86-display".into(),
                total_memory_bytes: Some(12 << 30),
                free_memory_bytes: Some(10 << 30),
                architecture: Some([8, 6]),
                platform: None,
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-sm120-compute".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
        ];
        let identities = vec![
            Some(NvmlDeviceIdentity {
                pci_location: (0, 1, 0),
                pci_device_id: 0x2504_10de,
                pci_subsystem_id: 0x1000_10de,
                architecture: [8, 6],
                total_memory: 12 << 30,
            }),
            Some(NvmlDeviceIdentity {
                pci_location: (0, 2, 0),
                pci_device_id: 0x2bb4_10de,
                pci_subsystem_id: 0x2000_10de,
                architecture: [12, 0],
                total_memory: 32 << 30,
            }),
        ];

        // Under default FASTEST_FIRST, NVML order cannot be assumed to match CUDA ordinals.
        assert!(!nvml_topology_matches_cuda(2, &devices, &identities, false, None));
        // Under explicit PCI_BUS_ID with modern GPUs in ascending PCI order, it matches.
        assert!(nvml_topology_matches_cuda(
            2,
            &devices,
            &identities,
            false,
            Some("PCI_BUS_ID"),
        ));
        // An inherited CUDA_VISIBLE_DEVICES mask always requires CUDA UUID mapping.
        assert!(!nvml_topology_matches_cuda(
            2,
            &devices,
            &identities,
            true,
            Some("PCI_BUS_ID"),
        ));

        // CUDA FASTEST_FIRST puts SM12.0 at ordinal 0 and SM8.6 at ordinal 1.
        let cuda_order = vec!["GPU-sm120-compute".to_owned(), "GPU-sm86-display".to_owned()];
        let topo = build_visible_gpu_topology(
            &devices,
            Some(&cuda_order),
            MemorySnapshot::default(),
            |_, _| false,
        );
        assert_eq!(topo.gpus.len(), 2);
        assert_eq!(topo.gpus[0].ordinal, 0);
        assert_eq!(topo.gpus[0].architecture, [12, 0]);
        assert_eq!(topo.gpus[1].ordinal, 1);
        assert_eq!(topo.gpus[1].architecture, [8, 6]);

        let cand = DeploymentCandidate {
            id: "sm120-tp1".into(),
            tensor_parallel: 1,
            architecture: [12, 0],
            resident: true,
            min_per_gpu_bytes: 20 << 30,
        };
        let sel = select_deployment_and_gpus(&topo, &[cand], None, None, None, None).unwrap();
        assert_eq!(sel.gpus, vec![0]);
        assert_eq!(crate::environment::visibility(&sel.gpus, None).unwrap(), "0");
    }

    #[test]
    fn visible_gpu_topology_remaps_nvlink_pairs_after_cuda_reordering() {
        use flare_helios::runtime_core::MemorySnapshot;

        // NVML 0 = SM8.6 display, NVML 1 & 2 = dual SM12.0 linked by NVLink.
        let devices = vec![
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-display".into(),
                total_memory_bytes: Some(12 << 30),
                free_memory_bytes: Some(10 << 30),
                architecture: Some([8, 6]),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-5090-a".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 2,
                uuid: "GPU-5090-b".into(),
                total_memory_bytes: Some(32 << 30),
                free_memory_bytes: Some(31 << 30),
                architecture: Some([12, 0]),
                platform: Some("gb202".into()),
                ..Default::default()
            },
        ];
        // Under FASTEST_FIRST, CUDA puts both SM12.0 GPUs at ordinals 0 and 1, SM8.6 at ordinal 2.
        let cuda_order = vec![
            "GPU-5090-a".to_owned(),
            "GPU-5090-b".to_owned(),
            "GPU-display".to_owned(),
        ];
        let topo = build_visible_gpu_topology(
            &devices,
            Some(&cuda_order),
            MemorySnapshot::default(),
            |nvml_a, nvml_b| matches!((nvml_a, nvml_b), (1, 2) | (2, 1)),
        );
        assert_eq!(
            topo.gpus.iter().map(|g| (g.ordinal, g.architecture)).collect::<Vec<_>>(),
            vec![(0, [12, 0]), (1, [12, 0]), (2, [8, 6])]
        );
        assert_eq!(topo.nvlink_pairs, vec![(0, 1)]);
    }
}
