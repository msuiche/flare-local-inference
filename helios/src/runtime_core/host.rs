/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host-backed CUDA VMM preserves recorded mailbox addresses when the device cannot
//! map registered host memory at the CPU virtual address (Windows WDDM, or Linux
//! devices with `HOST_REGISTER_SUPPORTED == 0` or `CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM == 0`).

use super::{Result, invalid};

/// Whether mapped host storage on `device` must use host-backed CUDA VMM
/// instead of registering host pages at an identical CPU/GPU virtual address.
///
/// # Safety
/// `driver` must be initialized and `device` must be a valid CUDA device ordinal.
pub unsafe fn use_host_vmm(driver: &super::driver::Driver, device: i32) -> Result<bool> {
    use super::driver;
    if cfg!(windows) {
        return Ok(true);
    }
    unsafe {
        let mut host_register_supported = 1;
        driver.check(
            "cuDeviceGetAttribute(HOST_REGISTER_SUPPORTED)",
            (driver.device_attribute)(
                &mut host_register_supported,
                driver::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
                device,
            ),
        )?;
        let mut can_use_host_pointer = 1;
        driver.check(
            "cuDeviceGetAttribute(CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM)",
            (driver.device_attribute)(
                &mut can_use_host_pointer,
                driver::CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                device,
            ),
        )?;
        Ok(host_register_supported == 0 || can_use_host_pointer == 0)
    }
}

fn ranges(
    allocations: impl Iterator<Item = (u64, usize)>,
    granularity: usize,
) -> Result<Vec<(u64, usize)>> {
    let granularity = granularity as u64;
    if !granularity.is_power_of_two() {
        return Err(invalid("invalid host allocation granularity"));
    }
    let ranges = allocations
        .map(|(address, bytes)| {
            let end = address
                .checked_add(bytes as u64)
                .and_then(|end| end.checked_add(granularity - 1))
                .ok_or_else(|| invalid("host allocation exceeds address space"))?;
            Ok((address & !(granularity - 1), end & !(granularity - 1)))
        })
        .collect::<Result<Vec<_>>>()?;
    let merged = super::merge_sorted_intervals(ranges);
    Ok(merged
        .into_iter()
        .map(|(start, end)| (start, (end - start) as usize))
        .collect())
}

// Windows can reject a large host backing allocation despite sufficient total
// memory. Bound physical handles without changing the reserved virtual range.
const HOST_ALLOCATION_LIMIT: usize = if cfg!(windows) { 128 << 30 } else { usize::MAX };

fn allocation_chunks(
    bytes: usize,
    granularity: usize,
    limit: usize,
) -> Result<impl Iterator<Item = (usize, usize)>> {
    if !granularity.is_power_of_two() || !bytes.is_multiple_of(granularity) {
        return Err(invalid("invalid host backing allocation granularity"));
    }
    let chunk_bytes = limit / granularity * granularity;
    if chunk_bytes == 0 {
        return Err(invalid(
            "host allocation granularity exceeds backing allocation limit",
        ));
    }
    Ok((0..bytes)
        .step_by(chunk_bytes)
        .map(move |offset| (offset, chunk_bytes.min(bytes - offset))))
}

/// Query host-backed CUDA VMM allocation properties and granularity for `device`.
/// Prefers `CU_MEM_LOCATION_TYPE_HOST_NUMA` (`kind = 3`) when `HOST_NUMA_VMM == 1`, and
/// falls back to `CU_MEM_LOCATION_TYPE_HOST` (`kind = 2`, `device = 0`) when the driver
/// supports generic host-backed VMM without NUMA location attributes (for example Windows
/// WDDM or older drivers). Returns `Ok(None)` when neither host VMM location is supported.
///
/// # Safety
/// `driver` must be initialized and `device` must be a valid CUDA device ordinal.
pub unsafe fn host_vmm_properties(
    driver: &super::driver::Driver,
    device: i32,
) -> Result<Option<(super::AllocationProperties, usize)>> {
    use super::driver;
    unsafe {
        let mut supported = 0;
        let numa_attr_ok = (driver.device_attribute)(
            &mut supported,
            driver::CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM,
            device,
        ) == 0;
        if numa_attr_ok && supported != 0 {
            let mut numa = 0;
            driver.check(
                "cuDeviceGetAttribute(HOST_NUMA_ID)",
                (driver.device_attribute)(
                    &mut numa,
                    driver::CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                    device,
                ),
            )?;
            let properties = super::AllocationProperties {
                kind: 1,
                handles: 0,
                location: super::Location {
                    kind: 3,
                    device: numa.max(0),
                },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut granularity = 0;
            driver.check(
                "cuMemGetAllocationGranularity(host_numa)",
                (driver.granularity)(&mut granularity, &properties, 0),
            )?;
            if !granularity.is_power_of_two() {
                return Err(invalid(format!(
                    "invalid host allocation granularity {granularity:#x}"
                )));
            }
            return Ok(Some((properties, granularity)));
        }
        // Fall back to generic CU_MEM_LOCATION_TYPE_HOST (kind = 2, device = 0).
        let properties = super::AllocationProperties {
            kind: 1,
            handles: 0,
            location: super::Location { kind: 2, device: 0 },
            windows: std::ptr::null_mut(),
            flags: [0; 8],
        };
        let mut granularity = 0;
        if (driver.granularity)(&mut granularity, &properties, 0) != 0 {
            return Ok(None);
        }
        if !granularity.is_power_of_two() {
            return Err(invalid(format!(
                "invalid host allocation granularity {granularity:#x}"
            )));
        }
        Ok(Some((properties, granularity)))
    }
}

impl super::NativeResources {
    pub(super) unsafe fn allocate_host(
        &mut self,
        core: &super::Core,
        phase: &crate::startup::Phase,
    ) -> Result<()> {
        use super::driver::Access;
        use super::{Location, Memory};

        if !core
            .allocations
            .iter()
            .any(|a| matches!(a.memory, Memory::MappedHost))
        {
            return Ok(());
        }
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let (properties, granularity) = host_vmm_properties(driver, self.device)?
                .ok_or_else(|| invalid("mapped core storage requires host-backed CUDA VMM"))?;
            let ranges = ranges(
                core.allocations
                    .iter()
                    .filter(|a| matches!(a.memory, Memory::MappedHost))
                    .map(|a| (a.address.unwrap(), a.nbytes)),
                granularity,
            )?;
            let access = [
                Access {
                    location: Location {
                        kind: properties.location.kind,
                        device: properties.location.device,
                    },
                    flags: 3,
                },
                Access {
                    location: Location {
                        kind: 1,
                        device: self.device,
                    },
                    flags: 3,
                },
            ];
            let bits = super::address_space::virtual_address_bits(self.device);
            for (address, bytes) in ranges {
                phase.check_cancelled()?;
                super::address_space::check_fits("host reservation", address, bytes as u64, bits)
                    .map_err(|error| invalid(format!("{error}; re-export the core for this GPU")))?;
                let chunks = allocation_chunks(bytes, granularity, HOST_ALLOCATION_LIMIT)?;
                let mut pointer = 0;
                driver.check(
                    "cuMemAddressReserve(host)",
                    (driver.reserve)(&mut pointer, bytes, granularity, address, 0),
                )?;
                self.reservations.push((pointer, bytes));
                if pointer != address {
                    return Err(invalid(format!(
                        "host CUDA address collision at {address:#x}"
                    )));
                }
                for (offset, chunk_bytes) in chunks {
                    let chunk_address = address + offset as u64;
                    let mut physical = 0;
                    driver.check(
                        "cuMemCreate(host)",
                        (driver.physical_create)(&mut physical, chunk_bytes, &properties, 0),
                    )?;
                    let map_status = (driver.map)(chunk_address, chunk_bytes, 0, physical, 0);
                    let release_status = (driver.physical_release)(physical);
                    driver.check("cuMemMap(host)", map_status)?;
                    self.host_mappings.push((chunk_address, chunk_bytes));
                    driver.check("cuMemRelease(host)", release_status)?;
                }
                driver.check(
                    "cuMemSetAccess(host)",
                    (driver.access)(address, bytes, access.as_ptr(), access.len()),
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_backing_chunks_preserve_coverage_and_alignment() {
        let granularity = 2 << 20;
        let limit = 128 << 30;
        for bytes in [
            0,
            granularity,
            limit,
            limit + granularity,
            218_764_410_880,
            3 * limit,
        ] {
            let chunks: Vec<_> = allocation_chunks(bytes, granularity, limit)
                .unwrap()
                .collect();
            let mut end = 0u128;
            for (offset, size) in chunks {
                assert_eq!(offset as u128, end);
                assert!(size > 0 && size <= limit);
                assert_eq!(offset % granularity, 0);
                assert_eq!(size % granularity, 0);
                end += size as u128;
            }
            assert_eq!(end, bytes as u128);
        }
        assert_eq!(
            allocation_chunks(limit + granularity, granularity, usize::MAX)
                .unwrap()
                .collect::<Vec<_>>(),
            [(0, limit + granularity)]
        );
        assert_eq!(
            allocation_chunks(3 * granularity, granularity, 2 * granularity + 1)
                .unwrap()
                .collect::<Vec<_>>(),
            [(0, 2 * granularity), (2 * granularity, granularity)]
        );
    }

    #[test]
    fn host_backing_chunks_reject_invalid_geometry() {
        assert!(allocation_chunks(4096, 0, 8192).is_err());
        assert!(allocation_chunks(4096, 3, 8192).is_err());
        assert!(allocation_chunks(4097, 4096, 8192).is_err());
        assert!(allocation_chunks(4096, 4096, 4095).is_err());
    }

    #[test]
    fn adjacent_host_pages_share_physical_backing() {
        let base = 0xc00_0000_0000;
        let result = ranges(
            [
                (base + 4096, 4096),
                (base + 8192, 4096),
                (base + (4 << 20), 4096),
            ]
            .into_iter(),
            2 << 20,
        )
        .unwrap();
        assert_eq!(result, [(base, 2 << 20), (base + (4 << 20), 2 << 20)]);
    }

    #[test]
    fn host_range_rounding_rejects_overflow() {
        assert!(ranges([(u64::MAX - 4095, 4096)].into_iter(), 2 << 20).is_err());
        assert!(ranges([(4096, 4096)].into_iter(), 0).is_err());
    }
    #[cfg(windows)]
    #[test]
    #[ignore = "requires one reserved CUDA device and over 200 GiB of free host memory"]
    fn host_vmm_large_backing_preserves_addresses_cuda() {
        assert_eq!(
            std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref(),
            Some(std::ffi::OsStr::new("1"))
        );
        use super::super::{Core, Memory, NativeResources, driver::Driver, format};
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut count = 0;
            driver
                .check("cuDeviceGetCount", (driver.device_count)(&mut count))
                .unwrap();
            assert_eq!(
                count, 1,
                "select one reserved GPU with CUDA_VISIBLE_DEVICES"
            );
            let capability = NativeResources::device_capability_before_context(0).unwrap();
            let mut core = Core {
                resources: Default::default(),
                architecture: capability.architecture,
                allocations: Vec::new(),
                modules: Vec::new(),
                functions: Vec::new(),
                graphs: Vec::new(),
                reservations: Vec::new(),
                execution: None,
                context: format::Context::default(),
                events: Vec::new(),
                external_extents: Vec::new(),
                strided_initializers: Vec::new(),
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(owner.context))
                .unwrap();
            let (_, granularity) = host_vmm_properties(&driver, owner.device).unwrap().unwrap();
            assert!((2 << 20..=64 << 20).contains(&granularity));
            let bytes = (200usize << 30) + granularity;
            let mut address = 0;
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut address, bytes, granularity, 0, 0),
                )
                .unwrap();
            driver
                .check("cuMemAddressFree", (driver.release_address)(address, bytes))
                .unwrap();
            core.allocations.push(format::Allocation {
                name: "host".into(),
                nbytes: bytes,
                alignment: granularity,
                file: None,
                data_spans: Vec::new(),
                sources: Vec::new(),
                relocations: Vec::new(),
                address: Some(address),
                memory: Memory::MappedHost,
                sizing: None,
            });
            let phase =
                crate::startup::StartupProgress::silent().phase("Allocate model memory", None);
            owner.allocate_host(&core, &phase).unwrap();
            let split = 128usize << 30;
            assert_eq!(owner.reservations, [(address, bytes)]);
            assert_eq!(
                owner.host_mappings,
                [(address, split), (address + split as u64, bytes - split)]
            );
            let offsets = [0, split - 4096, split, bytes - 4096];
            for offset in offsets {
                std::ptr::write_bytes((address + offset as u64) as *mut u8, 0x5a, 4096);
            }
            for offset in offsets {
                let pointer = address + offset as u64;
                let mut copied = [0u8; 4096];
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(copied.as_mut_ptr().cast(), pointer, copied.len()),
                    )
                    .unwrap();
                assert!(copied.iter().all(|&byte| byte == 0x5a));
                driver
                    .check(
                        "cuMemsetD8Async",
                        (driver.memset_d8_async)(pointer, 0xa5, copied.len(), std::ptr::null_mut()),
                    )
                    .unwrap();
                driver
                    .check("cuCtxSynchronize", (driver.context_sync)())
                    .unwrap();
                assert!(
                    std::slice::from_raw_parts(pointer as *const u8, copied.len())
                        .iter()
                        .all(|&byte| byte == 0xa5)
                );
            }
            eprintln!(
                "host VMM: {bytes} bytes in two physical allocations; CPU/GPU readback passed across the split"
            );
        }
    }
}
