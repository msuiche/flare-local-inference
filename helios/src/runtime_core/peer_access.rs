/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Access permissions for owned VMM mappings, including cache backing aliases.

use super::{
    NativeResources,
    cache_memory::SharedCachePlan,
    driver::{Access, Location},
};
use crate::Result;

/// `CU_MEM_ACCESS_FLAGS_PROT_READ`.
pub(super) const ACCESS_PROT_READ: i32 = 1;
/// `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`.
pub(super) const ACCESS_PROT_READWRITE: i32 = 3;

/// Attach `(owner, peer)` access flags to each `(address, nbytes)` mapping of allocation
/// `name`. A peer rank's read-only view of a cross-rank shared host-VMM chunk is `PROT_READ`
/// for every device; the rank-0 writer mapping of such a chunk is read-write for its owner and
/// `PROT_READ` for importing peers; every other mapping is read-write.
pub(super) fn flag_mappings(
    plan: Option<&SharedCachePlan>,
    name: &str,
    mappings: &[(u64, usize)],
) -> Vec<(u64, usize, i32, i32)> {
    let shared = plan.map(|plan| plan.shared_host_mappings(name)).unwrap_or_default();
    mappings
        .iter()
        .map(|&(address, nbytes)| {
            let (owner_flags, peer_flags) = match shared.get(&(address, nbytes as u64)) {
                Some(true) => (ACCESS_PROT_READ, ACCESS_PROT_READ),
                Some(false) => (ACCESS_PROT_READWRITE, ACCESS_PROT_READ),
                None => (ACCESS_PROT_READWRITE, ACCESS_PROT_READWRITE),
            };
            (address, nbytes, owner_flags, peer_flags)
        })
        .collect()
}

pub(super) fn grant_mappings_with_flags(
    owner: usize,
    name: &str,
    mappings: &[(u64, usize, i32, i32)],
    readers: &[(usize, i32)],
    mut grant: impl FnMut(&str, u64, usize, &[Access]) -> Result<()>,
) -> Result<()> {
    let mut access: Vec<Access> = Vec::with_capacity(readers.len());
    for &(address, nbytes, owner_flags, peer_flags) in mappings {
        access.clear();
        for &(rank, device) in readers {
            let flags = if rank == owner {
                owner_flags
            } else {
                peer_flags
            };
            access.push(Access {
                location: Location { kind: 1, device },
                flags,
            });
        }
        let operation = format!(
            "cuMemSetAccess owner_rank={owner} allocation={name:?} address={address:#x} bytes={nbytes} owner_flags={owner_flags} peer_flags={peer_flags} readers(rank,device)={readers:?}"
        );
        grant(&operation, address, nbytes, &access)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn grant_mappings(
    owner: usize,
    name: &str,
    mappings: &[(u64, usize)],
    readers: &[(usize, i32)],
    grant: impl FnMut(&str, u64, usize, &[Access]) -> Result<()>,
) -> Result<()> {
    let flagged: Vec<(u64, usize, i32, i32)> = mappings
        .iter()
        .map(|&(address, nbytes)| {
            (
                address,
                nbytes,
                ACCESS_PROT_READWRITE,
                ACCESS_PROT_READWRITE,
            )
        })
        .collect();
    grant_mappings_with_flags(owner, name, &flagged, readers, grant)
}

impl NativeResources {
    pub(super) unsafe fn grant_storage_access(&self, name: &str) -> Result<()> {
        let storage = &self.allocations[name];
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&storage.address)
            .map_or(local.as_slice(), Vec::as_slice);
        let flagged = flag_mappings(self.shared_cache_plan.as_ref(), name, &storage.mappings);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, ExecutionError, error::CudaError};

    #[test]
    fn each_backed_mapping_gets_one_combined_owner_and_importer_grant() {
        let mappings = [(0x200000, 0x200000), (0x400000, 0x200000)];
        let readers = [(8, 3), (9, 1)];
        let mut calls = Vec::new();
        grant_mappings(
            8,
            "latent-kv",
            &mappings,
            &readers,
            |_, address, bytes, access| {
                calls.push((address, bytes));
                assert_eq!(
                    access.iter().map(|a| a.location.device).collect::<Vec<_>>(),
                    [3, 1]
                );
                assert!(access.iter().all(|a| a.location.kind == 1 && a.flags == 3));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, mappings);
        // Unbacked runtime allocations have no mapping to grant during fixed allocation.
        grant_mappings(8, "latent-kv", &[], &readers, |_, _, _, _| {
            panic!("unbacked grant")
        })
        .unwrap();
        // A continuation alias of shared KV keeps its own owner-only permissions.
        grant_mappings(
            8,
            "state",
            &[(0x800000, 0x200000)],
            &[(8, 3)],
            |_, _, _, access| {
                assert_eq!(access.len(), 1);
                assert_eq!(access[0].location.device, 3);
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn failing_grant_identifies_the_range_and_preserves_driver_status() {
        let error = grant_mappings(
            8,
            "latent-kv",
            &[(0x200000, 0x200000), (0x400000, 0x200000)],
            &[(8, 3), (9, 1)],
            |operation, address, _, _| {
                if address == 0x200000 {
                    return Ok(());
                }
                Err(ExecutionError::Driver(CudaError {
                    operation: operation.into(),
                    code: 2,
                    name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                    description: "out of memory".into(),
                })
                .into())
            },
        )
        .unwrap_err();
        let Error::Execution(ExecutionError::Driver(driver)) = &error else {
            panic!("lost driver error")
        };
        assert_eq!(driver.code, 2);
        let message = error.to_string();
        for expected in [
            "cuMemSetAccess",
            "owner_rank=8",
            "latent-kv",
            "address=0x400000",
            "bytes=2097152",
            "[(8, 3), (9, 1)]",
            "CUDA_ERROR_OUT_OF_MEMORY",
        ] {
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn grant_mappings_with_flags_applies_prot_read_to_peer_shared_host_chunks() {
        let mappings = [
            (0x200000, 0x200000, ACCESS_PROT_READWRITE, ACCESS_PROT_READWRITE),
            (0x400000, 0x200000, ACCESS_PROT_READ, ACCESS_PROT_READ),
        ];
        let readers = [(1, 1)];
        let mut seen = Vec::new();
        grant_mappings_with_flags(
            1,
            "mla-kv",
            &mappings,
            &readers,
            |_, address, bytes, access| {
                assert_eq!(access.len(), 1);
                seen.push((address, bytes, access[0].flags));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            seen,
            vec![
                (0x200000, 0x200000, ACCESS_PROT_READWRITE),
                (0x400000, 0x200000, ACCESS_PROT_READ),
            ]
        );
    }

    #[test]
    fn shared_host_owner_mapping_grants_rw_to_owner_and_ro_to_importing_peers() {
        let mappings = [(0x400000, 0x200000, ACCESS_PROT_READWRITE, ACCESS_PROT_READ)];
        let readers = [(0, 0), (1, 1), (2, 2), (3, 3)];
        let mut observed = Vec::new();
        grant_mappings_with_flags(
            0,
            "kv",
            &mappings,
            &readers,
            |_, _, _, access| {
                observed.extend(access.iter().map(|a| (a.location.device, a.flags)));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            observed,
            vec![
                (0, ACCESS_PROT_READWRITE),
                (1, ACCESS_PROT_READ),
                (2, ACCESS_PROT_READ),
                (3, ACCESS_PROT_READ),
            ]
        );
    }
}
