/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A model core owns a disjoint resource bundle for every tensor-parallel rank.

use super::{
    AuthorizedCore, KvCacheLimit, LoadOptions, NativeResources,
    format::{Memory, Core, Reservation, invalid},
    payload::Files,
    protection::AuthorizedKind,
    protection::FilesRef,
    protobuf,
};
use crate::{Result, execution::ExecutionManifest, os::ThpAdvice, startup::StartupProgress};
use blake2::{Blake2b, Digest, digest::consts::U32};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{collections::HashSet, num::NonZeroU64, ops::ControlFlow, thread};

pub struct NativeModel {
    core_envelope_digest: [u8; 32],
    pub(super) ranks: Vec<NativeResources>,
    _core_files: Vec<std::sync::Arc<std::fs::File>>,
    pub(super) server_config: serde_json::Value,
    engram: Vec<(std::sync::Arc<crate::engram::Shared>, usize)>,
    pub(super) offload: flare_selene::offload::Startup,
    copy_gate: Option<std::sync::Arc<crate::offload::CopyEngineGate>>,
    gpu_codec_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    gpu_codecs: crate::offload::GpuCodecSleepHandle,
    cluster: Option<ClusterRank>,
    roce: Vec<Option<RoceSpec>>,
    #[cfg(feature = "server")]
    preloaded_frontend: Option<crate::server::PreloadedFrontend>,
}

/// Every count in this range uses the same resident graph set. Row and KV requirements
/// grow with the slot count, so the first miss bounds the remaining integer search.
fn highest_fitting_slots(
    first: usize,
    last: usize,
    mut fits: impl FnMut(usize) -> Result<bool>,
) -> Result<Option<usize>> {
    if fits(last)? {
        return Ok(Some(last));
    }
    let (mut low, mut high) = (first - 1, last);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if fits(mid)? {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok((low >= first).then_some(low))
}

/// Authenticated metadata and pinned input files shared by startup catalog selections.
struct LoadCatalog {
    core_envelope_digest: [u8; 32],
    cores: Vec<Core>,
    files: FilesRef,
    config: serde_json::Value,
    cluster: Option<ClusterRank>,
    roce: Vec<Option<RoceSpec>>,
    peer_memory: Vec<protobuf::wire::PeerMemory>,
    engram: Option<protobuf::wire::Engram>,
    options: LoadOptions,
    prepared_active: usize,
}

struct StagedCatalog {
    prepared: crate::model::PreparedContract,
    peer_readers: Vec<std::collections::HashMap<u64, Vec<usize>>>,
    engram: Vec<(crate::engram::Index, Vec<usize>)>,
    engram_tokens: Vec<usize>,
    has_scale_planes: bool,
    staging_bytes: u64,
}

/// The rank this host serves of a model whose ranks run on separate hosts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClusterRank {
    pub world: usize,
    pub rank: usize,
    /// Names the export; every host must load the same one.
    pub export_id: String,
}

/// A RoCEnante transport a rank's graphs launch: the pinned region and device counters (restored
/// at these addresses and zeroed), the transport geometry the kernels were compiled for, and the
/// HCAs and per-peer rails preparation verified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoceSpec {
    pub proxy_abi: u32,
    pub world: usize,
    pub rank: usize,
    pub region_address: u64,
    pub region_bytes: u64,
    pub counters_address: u64,
    pub counters_bytes: u64,
    pub slot_bytes: u64,
    pub pipe_bytes: u64,
    /// Per-rank capacity of the variable-length all-gather area (0 without one).
    pub varlen_bytes: u64,
    pub ctrl_offset: u64,
    /// True when any captured graph in this rank launches a closed-ring 1-hop collective kernel
    /// (`KIND_RING2_STEP1/2`, `KIND_RING_RS/AG/RSAG`) that requires `Shape::Ring`
    /// (`--roce-ring --roce-proxy`).
    pub requires_closed_ring_proxy: bool,
}

/// Returns true when a captured CUDA function symbol is a RoCEnante closed-ring 1-hop
/// collective kernel (`RoceRing2AllReduceLaunch` for `KIND_RING2_STEP1/2`, or
/// `_RoceRingScatterGatherLaunch` for `KIND_RING_RS/AG/RSAG`).
fn is_closed_ring_collective_symbol(symbol: &str) -> bool {
    symbol.contains("RoceRing2AllReduceLaunch") || symbol.contains("RoceRingScatterGatherLaunch")
}

pub(super) fn core_uses_closed_ring_collectives(core: &super::format::Core) -> bool {
    let referenced: HashSet<usize> = core
        .graphs
        .iter()
        .flat_map(|graph| graph.functions.iter().copied())
        .collect();
    core.functions
        .iter()
        .any(|f| referenced.contains(&f.id) && is_closed_ring_collective_symbol(&f.symbol))
}

fn bundle_uses_closed_ring_collectives(bundle: &protobuf::wire::BundleIndex) -> bool {
    bundle.graphs.iter().any(|graph| {
        graph.functions.iter().any(|&id| {
            usize::try_from(id)
                .ok()
                .and_then(|idx| bundle.functions.get(idx))
                .is_some_and(|f| is_closed_ring_collective_symbol(&f.symbol))
        })
    })
}

fn roce_spec(
    wire: protobuf::wire::RoceTransport,
    core: &super::format::Core,
) -> Result<RoceSpec> {
    let spec = RoceSpec {
        proxy_abi: wire.proxy_abi,
        world: wire.world as usize,
        rank: wire.rank as usize,
        region_address: wire.region_address,
        region_bytes: wire.region_bytes,
        counters_address: wire.counters_address,
        counters_bytes: wire.counters_bytes,
        slot_bytes: wire.slot_bytes,
        pipe_bytes: wire.pipe_bytes,
        varlen_bytes: wire.varlen_bytes,
        ctrl_offset: wire.ctrl_offset,
        requires_closed_ring_proxy: core_uses_closed_ring_collectives(core),
    };
    let within = |address: u64, nbytes: u64, memory: super::format::Memory| {
        core.allocations.iter().any(|a| {
            std::mem::discriminant(&a.memory) == std::mem::discriminant(&memory)
                && a.address.is_some_and(|base| {
                    base <= address
                        && address
                            .checked_add(nbytes)
                            .is_some_and(|end| end <= base + a.nbytes as u64)
                })
        })
    };
    if !(2..=16).contains(&spec.world) || spec.rank >= spec.world {
        return Err(invalid("RoCE transport geometry is inconsistent"));
    }
    let Some(seq_abi) = crate::execution::roce_proxy::RoceSeqAbi::from_core_abi(spec.proxy_abi)
    else {
        return Err(invalid(format!(
            "unsupported RoCE proxy ABI {}",
            spec.proxy_abi
        )));
    };
    let ctrl_bytes = seq_abi.ctrl_bytes();
    if spec.region_bytes == 0
        || spec
            .ctrl_offset
            .checked_add(ctrl_bytes)
            .is_none_or(|end| end > spec.region_bytes)
        || !within(
            spec.region_address,
            spec.region_bytes,
            super::format::Memory::MappedHost,
        )
        || !within(
            spec.counters_address,
            spec.counters_bytes,
            super::format::Memory::Device,
        )
    {
        return Err(invalid(
            "RoCE transport memory must lie in the rank's mapped host and device allocations",
        ));
    }
    Ok(spec)
}

fn validate_persistent_worker_topology(
    cores: &[Core],
    cluster: Option<&ClusterRank>,
) -> Result<()> {
    let has_worker = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| !execution.persistent_workers.is_empty())
    });
    if has_worker && (cores.len() > 1 || cluster.is_some()) {
        return Err(invalid(
            "persistent workers are only supported on single-rank cores",
        ));
    }
    Ok(())
}

fn validate_grammar_delivery_topology(
    cores: &[Core],
    cluster: Option<&ClusterRank>,
) -> Result<()> {
    let has_grammar_delivery = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| execution.grammar_delivery.is_some())
    });
    if has_grammar_delivery && (cores.len() > 1 || cluster.is_some()) {
        return Err(invalid(
            "grammar_delivery is only supported on single-rank cores",
        ));
    }
    Ok(())
}
/// Returns true only when every distinct pair of local GPUs has pairwise NVLink P2P access.
/// Falls back to `false` (treat as PCIe) when fewer than two ranks are local or NVML cannot
/// confirm NVLink connectivity.
fn all_nvlink_p2p(pci_bus_ids: &[String]) -> bool {
    if pci_bus_ids.len() < 2 {
        return false;
    }
    let Ok(nvml) = crate::nvml::Nvml::load() else {
        return false;
    };
    let mut handles = Vec::with_capacity(pci_bus_ids.len());
    for bus_id in pci_bus_ids {
        let Ok(c_bus_id) = std::ffi::CString::new(bus_id.as_str()) else {
            return false;
        };
        let Ok(handle) = nvml.device_by_pci_bus_id(&c_bus_id) else {
            return false;
        };
        handles.push(handle);
    }
    for i in 0..handles.len() {
        for j in (i + 1)..handles.len() {
            let forward = nvml.device_p2p_status(
                handles[i],
                handles[j],
                crate::nvml::P2P_CAPS_INDEX_NVLINK,
            );
            let reverse = nvml.device_p2p_status(
                handles[j],
                handles[i],
                crate::nvml::P2P_CAPS_INDEX_NVLINK,
            );
            if forward != Some(Ok(crate::nvml::P2P_STATUS_OK))
                || reverse != Some(Ok(crate::nvml::P2P_STATUS_OK))
            {
                return false;
            }
        }
    }
    true
}

/// Decides whether `CopyEngineGate` is required and whether single-host PCIe multi-rank
/// kernel peer-access graphs must be gated alongside Copy Engine `Node::Copy(Memory::Peer)` graphs.
fn copy_gate_policy(
    local_ranks: usize,
    all_nvlink: bool,
    has_peer_copy_nodes: bool,
    has_peer_access_graphs: bool,
) -> (bool, bool) {
    let gate_peer_access = local_ranks > 1 && !all_nvlink;
    let enable_gate = has_peer_copy_nodes || (gate_peer_access && has_peer_access_graphs);
    (gate_peer_access, enable_gate)
}

/// Reject cores that combine `Execution.async_transfers` with graphs containing Copy Engine
/// peer-to-peer copy nodes (`Memory::Peer`). Captured in-graph demand waits cannot yield to
/// `CopyEngineGate` without circular deadlock, and ungated concurrent Copy Engine H2D transfers
/// trigger PCIe TP>=2 Copy Engine deadlock.
fn validate_async_transfer_peer_copy_compatibility(
    has_peer_copy_nodes: bool,
    cores: &[Core],
) -> Result<()> {
    let has_async_transfers = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| !execution.async_transfers.is_empty())
    });
    if has_peer_copy_nodes && has_async_transfers {
        return Err(invalid(
            "Execution.async_transfers cannot accompany graphs with Copy Engine peer-to-peer copy nodes; \
             in-graph demand waits cannot serialize behind CopyEngineGate without deadlocking the Copy Engine",
        ));
    }
    Ok(())
}

/// The cluster an authorized core's ranks form: (world, export id), or None
/// when every rank runs on one host.
pub fn core_cluster(core: &AuthorizedCore) -> Option<(usize, String)> {
    match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index
            .cluster
            .as_ref()
            .map(|c| (c.world as usize, c.export_id.clone())),
        AuthorizedKind::Payload(payload) => {
            payload.cluster().map(|c| (c.world as usize, c.export_id))
        }
    }
}

/// Whether any captured graph in the authorized core invokes a closed-ring 1-hop RoCE
/// collective kernel (`KIND_RING2_STEP1/2`, `KIND_RING_RS/AG/RSAG`) that requires
/// `--roce-ring --roce-proxy` (`Shape::Ring`).
pub fn core_requires_closed_ring_proxy(core: &AuthorizedCore) -> bool {
    match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index
            .ranks
            .iter()
            .any(bundle_uses_closed_ring_collectives),
        AuthorizedKind::Payload(payload) => payload.requires_closed_ring_proxy(),
    }
}

/// What one rank's bundle needs from its GPU before its KV cache is allocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankNeeds {
    /// The compute capability the bundle was prepared for, as (major, minor).
    pub architecture: [i32; 2],
    /// Device bytes of the bundle's fixed allocations; capacity-sized allocations add their KV
    /// and state storage at load.
    pub device_bytes: u64,
}

/// Every rank bundle's needs, in index order: one entry per host of a multi-host core, or
/// one per GPU of a single-host tensor-parallel core.
pub fn rank_needs(core: &AuthorizedCore) -> Vec<RankNeeds> {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.rank_needs(),
    };
    index
        .ranks
        .iter()
        .map(|bundle| RankNeeds {
            architecture: [
                bundle.architecture.first().copied().unwrap_or(0),
                bundle.architecture.get(1).copied().unwrap_or(0),
            ],
            device_bytes: bundle
                .allocations
                .iter()
                .filter(|a| {
                    protobuf::wire::Memory::try_from(a.memory) == Ok(protobuf::wire::Memory::Device)
                })
                .map(|a| a.nbytes)
                .sum(),
        })
        .collect()
}

/// Bytes the core's serving contract reserves on each GPU beyond its allocations.
pub fn reserve_bytes(core: &AuthorizedCore) -> u64 {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.reserve_bytes(),
    };
    index
        .contract
        .as_ref()
        .and_then(|c| c.reserve_bytes)
        .unwrap_or(0)
}

/// The byte ranges of an authorized multi-host core, in offset order, that the host serving
/// `rank` reads. A copy holding only these, at the same offsets and length, verifies completely
/// and loads as that rank.
pub fn rank_ranges(
    core: &AuthorizedCore,
    rank: usize,
) -> Result<Vec<super::archive::CoreFile>> {
    let (archive, index) = match &core.kind {
        AuthorizedKind::Legacy { archive, index } => (archive, index),
        AuthorizedKind::Payload(payload) => return payload.rank_ranges(rank),
    };
    if index.cluster.is_none() {
        return Err(invalid(
            "only a multi-host core has ranks for separate hosts",
        ));
    }
    archive.rank_ranges(index, rank)
}

/// Startup agreement between ranks: register and approve pool memory, agree on any
/// runtime-sized `DEVICE_POOL` byte budgets, and choose the smallest cache capacity every host
/// can back.
pub trait CacheAgreement {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)>;

    /// Agree across cluster ranks on the physical byte size of each runtime-sized `DEVICE_POOL`
    /// allocation, taking the elementwise minimum before mapping.
    ///
    /// Single-host callers inherit this default because `allocate_caches` has already computed
    /// the minimum across all local ranks.
    fn device_pools(&mut self, local: &[u64]) -> Result<Vec<u64>> {
        Ok(local.to_vec())
    }

    /// Agree across cluster ranks on the device-VRAM KV page boundary (`0..device_pages` in
    /// device memory), taking the cluster minimum so rank zero's scheduler migrates only into
    /// pages backed by device memory on every rank.
    ///
    /// Single-host callers inherit this default because `allocate_caches` has already computed
    /// the minimum across all local ranks.
    fn device_pages(&mut self, local_device: u64) -> Result<u64> {
        Ok(local_device)
    }

    fn pool(
        &mut self,
        offer: crate::offload::shard::PoolOffer,
    ) -> Result<Option<crate::offload::shard::PoolPeers>> {
        if offer.enabled {
            return Err(invalid("a multi-host pool requires a rank rendezvous"));
        }
        Ok(None)
    }

    fn pool_approved(&mut self, approved: bool, _world: usize) -> Result<bool> {
        Ok(approved)
    }

    /// Require unanimous approval for a startup decision before ranks advance.
    fn all_ranks_accept(&mut self, local: bool, _world: usize) -> Result<bool> {
        // Legacy agreements implement an elementwise minimum of positive capacities.
        self.caches((1, if local { 2 } else { 1 }))
            .map(|(_, vote)| vote == 2)
    }

    /// Called immediately after local GPUs finish CUDA initialization and before
    /// model memory allocation or weight loading, with each rank's PCI bus ID.
    fn after_gpu_init(&mut self, _pci_bus_ids: &[String]) -> Result<()> {
        Ok(())
    }
}

impl<F: FnMut((u64, u64)) -> Result<(u64, u64)>> CacheAgreement for F {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)> {
        self(local)
    }
}

impl NativeModel {
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
    ) -> Result<Self> {
        unsafe { Self::load_agreeing(authorized, devices, options, progress, &mut Ok) }
    }

    /// Load an accepted core from either format, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank cores must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_model_agreeing(
        core: super::ModelCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        match core {
            super::ModelCore::Legacy(authorized) => unsafe {
                Self::load_agreeing(authorized, devices, options, progress, agree)
            },
            super::ModelCore::Payload(payload) => unsafe {
                let loadable = payload.is_loadable();
                Self::load_agreeing(
                    AuthorizedCore {
                        kind: AuthorizedKind::Payload(payload),
                        loadable,
                    },
                    devices,
                    options,
                    progress,
                    agree,
                )
            },
        }
    }
}

impl LoadCatalog {
    fn open(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
    ) -> Result<(Self, crate::startup::Phase)> {
        authorized.require_loadable()?;
        let core_envelope_digest = authorized.envelope_digest();
        let options = options.clone();
        let device_labels = options.device_labels.as_deref().unwrap_or(devices);
        if device_labels.len() != devices.len() {
            return Err(invalid("GPU label count must match selected devices"));
        }
        let phase = progress.phase("Prepare model", None);
        let (mut descriptor, mut legacy_bundles, mut ready_cores, files) = match authorized.kind {
            AuthorizedKind::Legacy { archive, index } => {
                let (descriptor, bundles) = super::protection::LoadedModelDescriptor::from_legacy(index);
                (descriptor, Some(bundles), None, FilesRef::Legacy(archive))
            }
            AuthorizedKind::Payload(core) => {
                let descriptor = core.loaded_descriptor()?;
                let (source, cores) = core.into_parts();
                (descriptor, None, Some(cores), FilesRef::Payload(source))
            }
        };
        // A multi-host core holds every rank; each host keeps only the bundle it serves, so
        // it never maps another rank's storage.
        let cluster = match (descriptor.cluster.take(), options.cluster_rank) {
            (Some(c), rank) => {
                let rank = rank.unwrap_or(0);
                // Verification checked that the core holds every rank of its cluster.
                if !(2..=16).contains(&(c.world as usize)) || c.export_id.is_empty() {
                    return Err(invalid(
                        "a multi-host core must hold every rank of its cluster",
                    ));
                }
                let position = files.rank_position(rank)?;
                if rank >= c.world as usize || position >= descriptor.rank_roce.len() {
                    return Err(invalid(format!(
                        "rank {rank} is outside the core's {} ranks",
                        c.world
                    )));
                }
                let selected_roce = descriptor.rank_roce.swap_remove(position);
                descriptor.rank_roce = vec![selected_roce];
                if let Some(bundles) = legacy_bundles.as_mut()
                    && position < bundles.len()
                {
                    let bundle = bundles.swap_remove(position);
                    *bundles = vec![bundle];
                }
                if let Some(cores) = ready_cores.as_mut()
                    && position < cores.len()
                {
                    // A cluster host serves exactly the rank it selected.
                    let selected = cores.swap_remove(position);
                    *cores = vec![selected];
                }
                Some(ClusterRank {
                    world: c.world as usize,
                    rank,
                    export_id: c.export_id,
                })
            }
            (None, Some(_)) => {
                return Err(invalid("--rank applies only to a multi-host core"));
            }
            (None, None) => None,
        };
        let transports = std::mem::take(&mut descriptor.rank_roce);
        if devices.len() != transports.len()
            || devices.iter().collect::<HashSet<_>>().len() != devices.len()
        {
            return Err(invalid(
                "model rank count must match distinct selected devices",
            ));
        }
        let mut cores = match ready_cores {
            Some(cores) => cores,
            None => legacy_bundles
                .unwrap_or_default()
                .into_iter()
                .map(protobuf::decode)
                .collect::<Result<Vec<_>>>()?,
        };
        if cores.is_empty() || cores.len() != devices.len() {
            return Err(invalid("model rank count differs from its cores"));
        }
        for core in &cores {
            core.validate()?;
            Files::validate(&files, core)?;
        }
        validate_persistent_worker_topology(&cores, cluster.as_ref())?;
        validate_grammar_delivery_topology(&cores, cluster.as_ref())?;
        let roce = transports
            .into_iter()
            .zip(&cores)
            .map(|(wire, core)| wire.map(|w| roce_spec(w, core)).transpose())
            .collect::<Result<Vec<_>>>()?;
        if roce.iter().flatten().any(|spec| {
            cluster
                .as_ref()
                .is_none_or(|c| (c.world, c.rank) != (spec.world, spec.rank))
        }) {
            return Err(invalid(
                "a RoCE transport requires its rank's cluster identity",
            ));
        }
        let serving = descriptor
            .contract
            .take()
            .ok_or_else(|| invalid("model core lacks a typed serving contract"))?;
        let diffusion_only = serving
            .model_contract
            .as_ref()
            .is_some_and(crate::core::schema::is_diffusion_only_contract);
        let mut server_config = protobuf::serving_contract(
            serving,
            cores
                .first()
                .and_then(|core| core.execution.as_ref())
                .ok_or_else(|| invalid("model core has no serving contract"))?
                .max_active,
        )?;
        if let Some(defaults) = descriptor.sampling_defaults.take() {
            server_config["sampling_defaults"] = protobuf::sampling_defaults(defaults)?;
        } else if !diffusion_only {
            return Err(invalid("model core lacks sampling defaults"));
        }
        server_config["frontend"] = protobuf::frontend_settings_for(
            descriptor
                .frontend
                .take()
                .ok_or_else(|| invalid("model core lacks frontend settings"))?,
            diffusion_only,
        )?;
        let mut assets = serde_json::Map::new();
        for asset in descriptor.assets {
            if !matches!(asset.name.as_str(), "tokenizer" | "chat_template") {
                return Err(invalid("unsupported runtime frontend asset"));
            }
            let span = asset
                .payload
                .ok_or_else(|| invalid("frontend asset lacks a payload"))?;
            let (_, offset) = files.source(&span)?;
            let asset_path = files.asset_path(&span)?;
            let value = serde_json::json!({ "path": asset_path, "offset": offset,
                "nbytes": span.nbytes, "sha256": asset.sha256 });
            if assets.insert(asset.name, value).is_some() {
                return Err(invalid("duplicate frontend asset"));
            }
        }
        server_config["assets"] = assets.into();
        let prepared_active = options.select(&mut cores, &mut server_config)?;
        let catalog = Self {
            core_envelope_digest,
            cores,
            files,
            config: server_config,
            cluster,
            roce,
            peer_memory: descriptor.peer_memory,
            engram: descriptor.engram,
            options,
            prepared_active,
        };
        Ok((catalog, phase))
    }

    fn stage(&mut self, devices: &[i32], phase: crate::startup::Phase) -> Result<StagedCatalog> {
        let Self {
            cores,
            files,
            config: server_config,
            cluster,
            peer_memory,
            engram: tables,
            options,
            ..
        } = self;
        let files = &*files;
        let table_count = tables.as_ref().map_or(0, |catalog| catalog.tables.len());
        let mut engram: Vec<(crate::engram::Index, Vec<usize>)> = Vec::new();
        if let Some(catalog) = tables.as_ref() {
            for (local, core) in cores.iter().enumerate() {
                let (rank, world) = cluster
                    .as_ref()
                    .map_or((local, cores.len()), |c| (c.rank, c.world));
                let index = super::engram::decode(
                    catalog.clone(),
                    files,
                    std::slice::from_ref(core),
                    rank,
                    world,
                )?;
                if let Some((_, ranks)) = engram
                    .iter_mut()
                    .find(|(existing, _)| existing.shares_delivery_with(&index))
                {
                    ranks.push(local);
                } else {
                    engram.push((index, vec![local]));
                }
            }
        }
        if options
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && engram.is_empty()
        {
            return Err(invalid(
                "embedding row cache requires an embedding table catalog",
            ));
        }
        let has_scale_planes = engram
            .iter()
            .flat_map(|(index, _)| &index.tables)
            .any(|table| table.planes.scales.is_some());
        options.validate_embedding_resident_scales(!engram.is_empty(), has_scale_planes)?;
        let engram_tokens = engram.iter().map(|(_, ranks)| {
            ranks.iter().flat_map(|rank| cores[*rank].execution.as_ref().unwrap().graphs.iter())
                .filter(|graph| crate::execution::GraphKind::try_from(graph.kind.as_str())
                    .is_ok_and(crate::engram::consumes))
                .map(|graph| super::protobuf::size(graph.packed_tokens()))
                .collect::<Result<Vec<_>>>()?.into_iter().max()
                .ok_or_else(|| invalid("embedding tables lack a consuming graph"))
        }).collect::<Result<Vec<_>>>()?;
        let staging_bytes = engram.iter().zip(&engram_tokens).try_fold(0u64,
            |total, ((index, ranks), tokens)| {
                total
                    .checked_add(crate::engram::staging_bytes(index, *tokens, ranks.len())?)
                    .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))
            })?;
        let prepared: crate::model::PreparedContract =
            serde_json::from_value(server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        if prepared
            .graphs
            .iter()
            .flat_map(|g| &g.embedding_tables)
            .any(|table| *table as usize >= table_count)
        {
            return Err(invalid("graph requires an absent embedding-table resource"));
        }
        let state_rows = server_config["state_rows"]
            .as_u64()
            .filter(|rows| *rows > 0 && *rows < i32::MAX as u64)
            .ok_or_else(|| invalid("model configuration requires a shared state-row pool"))?;
        for core in cores.iter() {
            core.validate()?;
            let pool = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|buffer| buffer.name == "state_pool")
                .ok_or_else(|| invalid("rank lacks continuation pool geometry"))?;
            if pool.dtype != "uint8"
                || pool.shape.len() != 2
                || pool.shape[0] != state_rows + 1
                || pool.shape[1] == 0
                || pool.strides != [pool.shape[1], 1]
                || pool.nbytes != pool.shape[0].checked_mul(pool.shape[1]).unwrap_or(0)
            {
                return Err(invalid(
                    "rank continuation pool differs from its serving capacity",
                ));
            }
            let reference = pool
                .reference
                .as_ref()
                .filter(|r| r.offset == 0)
                .ok_or_else(|| invalid("continuation storage must start at its allocation base"))?;
            if !core.allocations.iter().any(|a| {
                a.name == reference.allocation
                    && a.sizing.as_ref().is_some_and(|s| {
                        s.capacity == 0
                            && s.unit_bytes == pool.shape[1]
                            && s.maximum >= pool.shape[0]
                    })
            }) {
                return Err(invalid(
                    "continuation storage requires a matching runtime-sized allocation",
                ));
            }
            let capacity = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| {
                    b.dtype == "int64" && b.shape == [2] && b.strides == [1] && b.nbytes == 16
                })
                .and_then(|b| b.reference.as_ref())
                .ok_or_else(|| invalid("model requires a runtime memory capacity binding"))?;
            if !core.allocations.iter().any(|a| {
                a.name == capacity.allocation
                    && a.sizing.is_none()
                    && capacity
                        .offset
                        .checked_add(16)
                        .is_some_and(|n| n <= a.nbytes as u64)
            }) {
                return Err(invalid(
                    "runtime memory capacity must fit a fixed allocation",
                ));
            }
        }
        let mut allocations = Vec::new();
        let mut ranges = Vec::new();
        for core in cores.iter_mut() {
            // Peer allocations name storage another rank owns and are checked against the model index below.
            for allocation in core
                .allocations
                .iter()
                .filter(|a| !matches!(a.memory, Memory::Peer))
            {
                let address = allocation
                    .address
                    .ok_or_else(|| invalid("model allocations require recorded addresses"))?;
                let end = address
                    .checked_add(allocation.extent() as u64)
                    .ok_or_else(|| invalid("allocation range overflow"))?;
                allocations.push((address, end));
            }
            for reservation in core.reservations.drain(..) {
                ranges.push((
                    reservation.address,
                    reservation.address + reservation.nbytes as u64,
                ));
            }
        }
        allocations.sort_unstable();
        if allocations.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("rank allocation addresses overlap"));
        }
        ranges.sort_unstable();
        let mut merged: Vec<Reservation> = Vec::new();
        for (start, end) in ranges {
            if let Some(previous) = merged
                .last_mut()
                .filter(|r| start <= r.address + r.nbytes as u64)
            {
                previous.nbytes = (end.max(previous.address + previous.nbytes as u64)
                    - previous.address) as usize;
            } else {
                merged.push(Reservation {
                    address: start,
                    nbytes: (end - start) as usize,
                });
            }
        }
        cores[0].reservations = merged;
        validate_peer_memory(cores, peer_memory)?;
        let peer_readers = actual_peer_readers(cores, peer_memory);
        phase.finish(format!(
            "{} rank{}",
            devices.len(),
            if devices.len() == 1 { "" } else { "s" }
        ));
        Ok(StagedCatalog {
            prepared,
            peer_readers,
            engram,
            engram_tokens,
            has_scale_planes,
            staging_bytes,
        })
    }
}

struct EngramStartupSummary {
    storage: crate::engram::Storage,
    resident_scales: bool,
    promotion: crate::engram::EngramPromotionSummary,
    resident_bytes: u64,
    cache_bytes: u64,
    prefetch_active: bool,
}

fn format_engram_startup_summary(summary: &EngramStartupSummary) -> String {
    let resident_tables = summary.promotion.resident_tables;
    let total_tables = summary.promotion.total_tables;
    let label = match summary.storage {
        crate::engram::Storage::Ram => "RAM".to_string(),
        crate::engram::Storage::Disk if total_tables > 0 && resident_tables == total_tables => {
            "disk (all tables RAM)".to_string()
        }
        crate::engram::Storage::Disk if resident_tables > 0 && summary.resident_scales => {
            format!("disk ({resident_tables}/{total_tables} tables RAM, disk+RAM scales)")
        }
        crate::engram::Storage::Disk if resident_tables > 0 => {
            format!("disk ({resident_tables}/{total_tables} tables RAM)")
        }
        crate::engram::Storage::Disk if summary.resident_scales => {
            "disk weights, RAM scales".to_string()
        }
        crate::engram::Storage::Disk => "disk".to_string(),
    };
    let prefetch_note = if summary.prefetch_active {
        " · lookahead prefetch"
    } else {
        ""
    };
    let resident_detail = if summary.resident_bytes == 0 {
        String::new()
    } else {
        format!(
            "{:.1} GiB · ",
            summary.resident_bytes as f64 / (1u64 << 30) as f64
        )
    };
    let threshold_note = match (summary.storage, summary.promotion.next_promotion_bytes) {
        (crate::engram::Storage::Disk, Some(next_bytes)) => {
            format!(
                " · next RAM table at {}",
                crate::engram::format_promotion_threshold(next_bytes)
            )
        }
        _ => String::new(),
    };
    if summary.cache_bytes == 0 {
        format!("{resident_detail}{label}{threshold_note}")
    } else {
        format!(
            "{resident_detail}{label} · {:.0} MiB row cache{prefetch_note}{threshold_note}",
            summary.cache_bytes as f64 / (1u64 << 20) as f64
        )
    }
}
impl NativeModel {
    /// Load as [`NativeModel::load`] does, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_agreeing(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        progress.check_cancelled()?;
        let (mut catalog, mut phase) = LoadCatalog::open(authorized, devices, options, progress)?;
        let mut active = catalog.prepared_active;
        loop {
            match unsafe {
                Self::load_catalog(
                    &mut catalog,
                    devices,
                    progress,
                    agree,
                    active,
                    phase,
                )
            }? {
                ControlFlow::Break(model) => return Ok(model),
                ControlFlow::Continue(smaller) => {
                    active = smaller;
                    phase = progress.phase("Prepare smaller batch graphs", None);
                }
            }
        }
    }

    fn prepare_batch_graphs(
        &mut self,
        cores: &[Core],
        files: &FilesRef,
        progress: &StartupProgress,
        active: usize,
        codec_gpu_module: Option<&str>,
        reserve_codec_partition: bool,
        free_before_upload: Option<&AtomicU64>,
    ) -> Result<()> {
        let kernels = cores.iter().map(|p| p.functions.len() as u64).sum::<u64>();
        let modules = cores.iter().map(|p| p.modules.len() as u64).sum::<u64>();
        let phase = progress.phase("Prepare kernels", Some(kernels + modules));
        let gpu_codec_cubins = self.gpu_codec_cubins.clone();
        let recorded_stack_limit = cores
            .first()
            .and_then(|core| super::stack_limit::recorded_stack_limit(&core.context.limits));
        self.parallel(cores, files, |rank, core, path| unsafe {
            let codec_cubin = gpu_codec_cubins.get(rank.rank).map(|c| c.as_slice());
            rank.prepare_kernels_with_codec(
                path,
                core,
                &phase,
                codec_gpu_module,
                reserve_codec_partition,
                codec_cubin,
                free_before_upload,
            )
        })?;
        let summary = super::stack_limit::format_kernel_stack_summary(
            kernels,
            cores.len(),
            recorded_stack_limit,
            self.ranks
                .iter()
                .map(|rank| (rank.applied_stack_limit.as_ref(), &rank.kernel_stack)),
        );
        phase.finish(summary);
        let loaded_before: usize = self.ranks.iter().map(|rank| rank.names.len()).sum();
        let nodes = cores
            .iter()
            .flat_map(|p| &p.graphs)
            .map(|graph| graph.node_count as u64 + 1)
            .sum();
        let phase = progress.phase("Prepare execution", Some(nodes));
        self.parallel(cores, files, |rank, core, files| unsafe {
            rank.prepare_graphs(files, core, &phase)
        })?;
        let loaded: usize = self.ranks.iter().map(|rank| rank.names.len()).sum();
        phase.finish(format!("concurrency {active} · {} graphs uploaded", loaded - loaded_before));
        Ok(())
    }

    /// The smallest graph set belongs to every candidate. Its measured CUDA footprint
    /// estimates larger catalogs. An optimistic check can rule out an upload. The final
    /// choice uses the measured budget after upload.
    fn fit_batch_graphs(
        &mut self,
        core: &mut Core,
        files: &FilesRef,
        progress: &StartupProgress,
        maximum: usize,
        estimate_first: bool,
        contract: &crate::model::PreparedContract,
        options: &LoadOptions,
        initial: &[super::memory::MemorySnapshot],
        embedding_memory: super::memory::EmbeddingHostMemory,
    ) -> Result<ControlFlow<usize, usize>> {
        use super::memory::{CacheSizing, CacheSizingMode};
        use super::selection::{BatchCatalog, batch_catalog_ranges, batch_resource_bytes};
        let codec = super::selection::codec_gpu_module(&self.server_config).map(str::to_owned);
        let codec = codec.as_deref();
        let ranges = batch_catalog_ranges(core, maximum);
        let catalog = BatchCatalog::take(core);
        let fits = |model: &mut Self, core: &mut Core, slots, additional_device_bytes| {
            let result = unsafe {
                model.size_caches(
                    std::slice::from_mut(core),
                    contract,
                    progress,
                    slots,
                    CacheSizingMode::Probe {
                        additional_device_bytes,
                    },
                    &mut |local| Ok(local),
                    options,
                    initial,
                    embedding_memory,
                )
            }?;
            match result {
                CacheSizing::CandidateFits(fit) => Ok(fit),
                _ => unreachable!("read-only cache sizing must return a vote"),
            }
        };
        let free_before_upload = AtomicU64::new(0);
        let mut index = 0;
        let mut selected = 1;
        let mut reload = false;
        while let Some(&(first, last)) = ranges.get(index) {
            catalog.select(core, last, codec)?;
            if first > 1 && !fits(self, core, first, 0)? {
                // If a projected jump was too large, try the unmeasured intermediate catalogs
                // against the same live context. No additional code has been loaded yet.
                if first > selected + 1 {
                    index = ranges.partition_point(|&(_, end)| end <= selected);
                    continue;
                }
                break;
            }
            match self.prepare_batch_graphs(
                std::slice::from_ref(core),
                files,
                progress,
                last,
                codec,
                false,
                (index == 0 && estimate_first && ranges.len() > 1).then_some(&free_before_upload),
            ) {
                Err(crate::Error::Execution(crate::ExecutionError::Driver(error)))
                    if first > 1 && error.code == super::driver::CUDA_ERROR_OUT_OF_MEMORY =>
                {
                    selected = first - 1;
                    reload = true;
                    break;
                }
                result => result?,
            }
            let best = highest_fitting_slots(first, last, |slots| {
                if slots == 1 {
                    Ok(true)
                } else {
                    fits(self, core, slots, 0)
                }
            })?;
            let Some(best) = best else {
                // Even the first count in this catalog misses. A fresh context releases the
                // uploaded resources. Search below this measured upper bound on the retry.
                selected = first - 1;
                reload = true;
                break;
            };
            selected = best;
            if best < last {
                break;
            }
            index += 1;
            if index == 1 && estimate_first && index < ranges.len() {
                let resident = free_before_upload.load(Ordering::Relaxed)
                    .saturating_sub(unsafe { self.ranks[0].available_memory()? } as u64);
                if let Some(base_bytes) = batch_resource_bytes(core, codec).filter(|_| resident > 0)
                {
                    let mut predicted = selected;
                    for candidate in (index..ranges.len()).rev() {
                        let (_, slots) = ranges[candidate];
                        catalog.select(core, slots, codec)?;
                        let Some(bytes) = batch_resource_bytes(core, codec) else {
                            break;
                        };
                        let extra = (u128::from(resident)
                            * u128::from(bytes.saturating_sub(base_bytes)))
                        .div_ceil(u128::from(base_bytes))
                        .min(u128::from(u64::MAX)) as u64;
                        if fits(self, core, slots, extra)? {
                            index = candidate;
                            predicted = slots;
                            break;
                        }
                    }
                    progress.phase("Estimate concurrency", None).finish(format!(
                        "{predicted} of {maximum} · measured base catalog {} MiB",
                        resident >> 20
                    ));
                }
            }
        }
        // The last metadata-only probe can describe a larger catalog than the selected one.
        catalog.select(core, selected, codec)?;
        Ok(if reload {
            ControlFlow::Continue(selected)
        } else {
            ControlFlow::Break(selected)
        })
    }

    /// A cold retry releases CUDA memory retained by a rejected graph catalog.
    unsafe fn load_catalog(
        catalog: &mut LoadCatalog,
        devices: &[i32],
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
        active: usize,
        phase: crate::startup::Phase,
    ) -> Result<ControlFlow<Self, usize>> {
        progress.check_cancelled()?;
        let StagedCatalog {
            prepared,
            peer_readers,
            mut engram,
            engram_tokens,
            has_scale_planes,
            staging_bytes,
        } = catalog.stage(devices, phase)?;
        let LoadCatalog {
            core_envelope_digest,
            cores,
            files,
            config: server_config,
            cluster,
            roce,
            options,
            prepared_active,
            ..
        } = catalog;
        let core_envelope_digest = *core_envelope_digest;
        let prepared_active = *prepared_active;
        let files = &*files;
        let device_labels = options.device_labels.as_deref().unwrap_or(devices);
        let mut va_guard = Some(super::va_guard::acquire(cores));
        // Distribution and verification can fill shared DRAM before CUDA creates its context.
        Files::release_page_cache(files);
        // Windows direct reads can stall while any buffered handle remains open.
        // Keep every shard's write/delete exclusion through unbuffered guards;
        // the buffered startup readers close when loading returns.
        let core_files = files.retained_files()?;
        let codec_gpu_module = super::selection::codec_gpu_module(&server_config).map(str::to_owned);
        let gpu_codec_cubins = if options.prefix_cache.compression == crate::offload::KvCompression::Gpu
        {
            let name = codec_gpu_module.as_deref().ok_or_else(|| {
                invalid(
                    "GPU checkpoint compression requested, but this core was exported without embedded GPU codec kernels; use --lossless-kv-compression cpu or re-export the core",
                )
            })?;
            let mut cubins = Vec::with_capacity(cores.len());
            for (rank_idx, core) in cores.iter().enumerate() {
                let module = core
                    .modules
                    .iter()
                    .find(|m| m.name == name)
                    .ok_or_else(|| {
                        invalid(format!(
                            "rank {rank_idx} core is missing embedded GPU codec module {name:?}"
                        ))
                    })?;
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid(format!(
                        "rank {rank_idx} GPU codec module {name:?} is not a compiled cubin"
                    )));
                }
                cubins.push(std::sync::Arc::new(image));
            }
            cubins
        } else {
            Vec::new()
        };
        let mut model = Self {
            core_envelope_digest,
            _core_files: core_files,
            ranks: Vec::new(),
            server_config: server_config.clone(),
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            gpu_codec_cubins,
            gpu_codecs: crate::offload::GpuCodecSleepHandle::default(),
            cluster: cluster.clone(),
            roce: roce.clone(),
            #[cfg(feature = "server")]
            preloaded_frontend: None,
        };
        #[cfg(feature = "server")]
        let frontend_preload = FrontendPreloadGuard::new(
            model
                .cluster
                .is_none()
                .then(|| {
                    let snapshot = model.server_config.clone();
                    thread::Builder::new()
                        .name("flare-frontend-preload".into())
                        .spawn(move || crate::server::preload_frontend(&snapshot).ok())
                        .ok()
                })
                .flatten(),
        );
        // Keep ownership outside the fallible load so cancellation can report
        // whether every rank drained after the scoped loaders joined.
        let result = (|| unsafe {
            progress.check_cancelled()?;
            let phase = progress.phase(
                if devices.len() == 1 {
                    "Initialize GPU"
                } else {
                    "Initialize GPUs"
                },
                None,
            );
            let before_contexts = if matches!(
                options.memory_limit,
                Some(super::MemoryLimit::Bytes(_) | super::MemoryLimit::Fraction(_))
            ) {
                Some(
                    devices
                        .iter()
                        .map(|&device| NativeResources::memory_before_context(device))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                None
            };
            let reserve_codec_partition = options.prefix_cache.enabled()
                && options.prefix_cache.compression == crate::offload::KvCompression::Gpu;
            for (core, device) in cores.iter().zip(devices) {
                progress.check_cancelled()?;
                model.ranks.push(NativeResources::initialize_with_options(
                    core,
                    *device,
                    reserve_codec_partition,
                )?);
            }
            let rank_devices: Vec<_> = model.ranks.iter().map(|rank| rank.device).collect();
            for (owner, rank) in model.ranks.iter_mut().enumerate() {
                rank.rank = owner;
                for (&address, readers) in &peer_readers[owner] {
                    rank.peer_readers.insert(
                        address,
                        readers
                            .iter()
                            .map(|&reader| (reader, rank_devices[reader]))
                            .collect(),
                    );
                }
            }
            phase.finish(
                cores
                    .iter()
                    .zip(device_labels)
                    .map(|(core, device)| {
                        format!(
                            "GPU {device} · SM{}{}",
                            core.architecture[0], core.architecture[1]
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" / "),
            );
            let pci_bus_ids = model
                .ranks
                .iter()
                .map(NativeResources::pci_bus_id)
                .collect::<Result<Vec<_>>>()?;
            agree.after_gpu_init(&pci_bus_ids)?;
            let has_engram = !engram.is_empty();
            let engram_weight_bytes = engram
                .iter()
                .flat_map(|(index, _)| &index.tables)
                .try_fold(0u64, |bytes, table| {
                    bytes
                        .checked_add(table.planes.weights.resident_bytes()? as u64)
                        .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
                })?;
            let engram_scale_bytes = engram
                .iter()
                .flat_map(|(index, _)| &index.tables)
                .filter_map(|table| table.planes.scales.as_ref())
                .try_fold(0u64, |bytes, plane| {
                    bytes
                        .checked_add(plane.resident_bytes()? as u64)
                        .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
                })?;
            let engram_prefetch_queue_bytes =
                engram.iter().try_fold(0u64, |total, (index, ranks)| {
                    total
                        .checked_add(crate::engram::prefetch_queue_bytes(index, ranks.len())?)
                        .ok_or_else(|| invalid("embedding prefetch queue exceeds the memory budget"))
                })?;
            let any_integrated = model.ranks.iter().any(|rank| rank.integrated);
            let initial = match before_contexts {
                Some(initial) => initial,
                None => model
                    .ranks
                    .iter()
                    .map(|rank| rank.memory_snapshot())
                    .collect::<Result<Vec<_>>>()?,
            };
            let disk_resident_scales = has_scale_planes
                && options
                    .embedding_table_resident_scales
                    .unwrap_or(!any_integrated);
            let smallest_table_weight_bytes =
                crate::engram::smallest_logical_table_promo_bytes(&engram, disk_resident_scales)?;
            let embedding_profile = super::policy::EmbeddingProfile {
                has_tables: has_engram,
                has_scale_planes,
                has_prefetch_mailboxes: engram_prefetch_queue_bytes > 0,
                weight_bytes: engram_weight_bytes,
                scale_bytes: engram_scale_bytes,
                smallest_table_weight_bytes,
                staging_and_queue_bytes: staging_bytes.saturating_add(engram_prefetch_queue_bytes),
            };
            let resolved_embedding = if !has_engram {
                super::policy::ResolvedEmbeddingPlan::default()
            } else if any_integrated {
                let fixed_model_bytes = cores
                    .iter()
                    .zip(&model.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |acc, (core, _)| {
                        Ok::<u64, crate::Error>(
                            acc.saturating_add(super::memory::fixed_bytes(core, true)?),
                        )
                    })?;
                let min_device_pool_bytes = cores
                    .iter()
                    .zip(&model.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |acc, (core, _)| {
                        Ok::<u64, crate::Error>(
                            acc.saturating_add(super::memory::min_device_pool_bytes(core)?),
                        )
                    })?;
                let min_free = initial
                    .iter()
                    .zip(&model.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free)
                    .min()
                    .unwrap_or(0);
                let min_total = initial
                    .iter()
                    .zip(&model.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.total)
                    .min()
                    .unwrap_or(0);
                let default_headroom =
                    super::memory::headroom(&model.server_config, Some(&prepared))?;
                let context_tokens = model.server_config["max_sequence_tokens"]
                    .as_u64()
                    .unwrap_or(0);
                let rank_integrated: Vec<bool> =
                    model.ranks.iter().map(|r| r.integrated).collect();
                let draft_page_offset = super::memory::draft_page_offset(&prepared);
                let kv_concurrency_bytes = unified_kv_priority_bytes(
                    cores,
                    &rank_integrated,
                    options.kv_cache_limit,
                    options.max_concurrency,
                    prepared_active,
                    context_tokens,
                    prepared.cache.page_tokens as u64,
                    draft_page_offset,
                );
                match super::policy::plan_unified_memory(super::policy::UnifiedMemoryRequest {
                    memory: super::memory::MemorySnapshot {
                        free: min_free,
                        total: min_total,
                    },
                    memory_limit: options.memory_limit,
                    default_headroom,
                    fixed_model_bytes,
                    min_device_pool_bytes,
                    kv_concurrency_context_bytes: kv_concurrency_bytes,
                    embedding: embedding_profile,
                    explicit_embedding_storage: options.embedding_table_storage,
                    explicit_embedding_cache_bytes: options.embedding_table_cache_bytes,
                    explicit_resident_scales: options.embedding_table_resident_scales,
                    no_embedding_prefetch: options.no_embedding_table_prefetch,
                }) {
                    Ok(plan) => plan.embedding,
                    Err(_) => super::policy::resolve_auto_embedding_plan(
                        embedding_profile,
                        0,
                        true,
                        options.embedding_table_storage,
                        options.embedding_table_cache_bytes,
                        options.embedding_table_resident_scales,
                        options.no_embedding_table_prefetch,
                    ),
                }
            } else {
                let host = super::memory::host_ram_bytes().unwrap_or_default();
                let fixed_mapped_host: u64 = cores
                    .iter()
                    .flat_map(|c| &c.allocations)
                    .filter(|a| a.sizing.is_none() && matches!(a.memory, Memory::MappedHost))
                    .fold(0u64, |acc, a| acc.saturating_add(a.nbytes as u64));
                #[cfg(windows)]
                let wddm_non_local_budget = model
                    .ranks
                    .iter()
                    .filter(|r| !r.integrated)
                    .filter_map(|rank| {
                        rank.wddm_adapter
                            .get_or_init(|| super::wddm::Adapter::open(rank.device))
                            .as_ref()
                            .and_then(|adapter| adapter.non_local_memory())
                            .map(|(budget, usage)| budget.saturating_sub(usage))
                    })
                    .min();
                #[cfg(not(windows))]
                let wddm_non_local_budget: Option<u64> = None;

                let has_kv_planes = cores.iter().any(|core| {
                    core.allocations
                        .iter()
                        .any(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 1))
                });
                let raw_page_tokens = model.server_config["page_tokens"].as_u64().unwrap_or(0);
                let zero_kv =
                    !has_kv_planes && raw_page_tokens == 0 && prepared.cache.page_tokens == 0;
                let page_width = prepared.cache.page_tokens as u64;
                let page_tokens = if zero_kv { 0 } else { raw_page_tokens };
                let active_slots = options.max_concurrency.unwrap_or(prepared_active) as u64;
                let context_tokens = model.server_config["max_sequence_tokens"]
                    .as_u64()
                    .unwrap_or(0);
                let width = cores[0]
                    .execution
                    .as_ref()
                    .map(|exec| {
                        exec.graphs
                            .iter()
                            .filter_map(|graph| {
                                prepared
                                    .graph(&graph.name)
                                    .ok()
                                    .map(|g| g.state_rows_per_request as u64)
                            })
                            .max()
                            .unwrap_or(1)
                    })
                    .unwrap_or(1);
                let draft_page_offset = super::memory::draft_page_offset(&prepared);
                let extent = cores
                    .iter()
                    .flat_map(|core| &core.allocations)
                    .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
                    .map(|s| s.maximum)
                    .min()
                    .unwrap_or(0);
                let ceiling = if !zero_kv && context_tokens > 0 && page_width > 0 {
                    match super::memory::page_ceiling(
                        options.kv_cache_limit,
                        false,
                        context_tokens,
                        active_slots,
                        &prepared,
                    ) {
                        Ok(limit) => limit,
                        Err(_)
                            if options.max_concurrency.is_none()
                                && matches!(options.kv_cache_limit, KvCacheLimit::Tokens(_)) =>
                        {
                            super::memory::page_ceiling(
                                options.kv_cache_limit,
                                false,
                                context_tokens,
                                1,
                                &prepared,
                            )
                            .ok()
                            .flatten()
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                };
                let minimum_pages = if !zero_kv && page_tokens > 0 {
                    super::memory::minimum_kv_pages(active_slots, page_tokens, ceiling)
                        .unwrap_or(0)
                } else {
                    0
                };
                let kv_floor_pages = if !zero_kv && page_width > 0 && context_tokens > 0 {
                    super::policy::discrete_auto_kv_floor_pages(
                        context_tokens,
                        page_width,
                        draft_page_offset,
                        active_slots,
                        ceiling.map(|c| c.maximum),
                        extent,
                    )
                } else {
                    0
                };
                let host_vmm_supported = super::memory::host_vmm_supported_for_cores(
                    &model.ranks,
                    cores,
                    zero_kv,
                    options.kv_cache_extend,
                );
                let rank_integrated: Vec<bool> =
                    model.ranks.iter().map(|r| r.integrated).collect();
                let os_reserve = flare_selene::offload::host_reserve_bytes(host.total);
                let host_avail_pinned = {
                    let base = host
                        .free
                        .saturating_sub(fixed_mapped_host)
                        .saturating_sub(if options.pool_ram_limit.is_none() {
                            os_reserve
                        } else {
                            0
                        });
                    wddm_non_local_budget.map_or(base, |wddm| {
                        base.min(wddm.saturating_sub(fixed_mapped_host))
                    })
                };
                let default_headroom =
                    super::memory::headroom(&model.server_config, Some(&prepared))?;
                let est_avail: Vec<u64> = cores
                    .iter()
                    .zip(&initial)
                    .map(|(core, snap)| {
                        let fixed = super::memory::fixed_bytes(core, false).unwrap_or(0);
                        super::memory::limited_budget(
                            *snap,
                            0,
                            options.memory_limit,
                            default_headroom,
                            false,
                            fixed,
                        )
                        .unwrap_or(0)
                    })
                    .collect();
                let device_totals: Vec<u64> = initial.iter().map(|s| s.total).collect();
                let vram_kv_pages = if !zero_kv && page_tokens > 0 && page_width > 0 {
                    super::memory::estimate_post_pool_vram_kv_pages(
                        cores,
                        &est_avail,
                        &device_totals,
                        &rank_integrated,
                        active_slots,
                        width,
                        page_tokens,
                        page_width,
                        minimum_pages,
                        ceiling,
                        host_avail_pinned,
                        host.total,
                        options,
                    )
                    .unwrap_or(0)
                } else {
                    0
                };
                let async_wanted = super::memory::async_transfer_host_wanted_bytes(
                    cores,
                    &rank_integrated,
                    host_avail_pinned,
                    host.total,
                    options.pool_ram_limit,
                );
                let discrete_ranks = rank_integrated.iter().filter(|&&i| !i).count() as u64;
                super::policy::plan_discrete_host_memory(
                    super::policy::DiscreteHostMemoryRequest {
                        host_ram_free: host.free,
                        host_ram_total: host.total,
                        apply_host_reserve: true,
                        wddm_non_local_budget,
                        fixed_mapped_host,
                        local_ranks: discrete_ranks,
                        vram_kv_pages,
                        kv_max_pages: ceiling.map_or(extent, |limit| limit.maximum.min(extent)),
                        page_width,
                        kv_floor_pages,
                        spillable_bytes_per_page_per_rank:
                            super::memory::spillable_kv_bytes_per_page(cores),
                        kv_extend_mode: options.kv_cache_extend,
                        host_vmm_supported,
                        has_spillable_kv: super::memory::has_spillable_kv_plane(cores),
                        async_host_pool_wanted_bytes: async_wanted,
                        embedding: embedding_profile,
                        explicit_embedding_storage: options.embedding_table_storage,
                        explicit_embedding_cache_bytes: options.embedding_table_cache_bytes,
                        explicit_resident_scales: options.embedding_table_resident_scales,
                        no_embedding_prefetch: options.no_embedding_table_prefetch,
                    },
                )
                .embedding
            };
            let base_engram_plan = super::memory::engram_host_plan_from_resolved(
                has_engram,
                resolved_embedding,
                engram_weight_bytes,
                engram_scale_bytes,
                staging_bytes,
                engram_prefetch_queue_bytes,
            )?;
            let (engram_plan, engram_storage_plan) = super::memory::refine_engram_plan(
                base_engram_plan,
                &engram,
                &engram_tokens,
                any_integrated,
                options,
            )?;
            let embedding_table_storage = engram_plan.storage;
            let engram_promotion = engram_storage_plan.promotion;
            let engram_group_plans = engram_storage_plan.group_plans;
            let embedding_table_resident_scales = engram_plan.resident_scales;
            let embedding_table_prefetch = engram_plan.prefetch_enabled;
            let embedding_table_prefetch_queue_bytes = engram_plan.prefetch_queue_bytes;
            let embedding_host_bytes = engram_plan.total_bytes;
            let resident_bytes = engram_plan.resident_bytes;
            let defer_engram_row_cache = engram_plan.defer_row_cache;
            let embedding_memory = engram_plan.host_memory(defer_engram_row_cache);
            #[cfg(target_os = "linux")]
            let embedding_thp = if resident_bytes == 0 {
                ThpAdvice::Default
            } else {
                crate::os::anon_thp_advice(resident_bytes as usize)
            };
            #[cfg(not(target_os = "linux"))]
            let embedding_thp = ThpAdvice::Default;

            struct EngramBgGuard {
                handle: Option<
                    thread::JoinHandle<
                        Result<Vec<(Vec<usize>, usize, crate::engram::PreparedReaders)>>,
                    >,
                >,
                cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
            }
            impl EngramBgGuard {
                fn none() -> Self {
                    Self {
                        handle: None,
                        cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    }
                }
                fn finish(
                    &mut self,
                ) -> Result<Vec<(Vec<usize>, usize, crate::engram::PreparedReaders)>> {
                    match self.handle.take() {
                        None => Ok(Vec::new()),
                        Some(handle) => handle
                            .join()
                            .map_err(|_| invalid("background embedding table loader panicked"))?,
                    }
                }
            }
            impl Drop for EngramBgGuard {
                fn drop(&mut self) {
                    if let Some(handle) = self.handle.take() {
                        self.cancel
                            .store(true, std::sync::atomic::Ordering::Release);
                        let _ = handle.join();
                    }
                }
            }
            let engram_loaded_bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let mut engram_group_plans = engram_group_plans;
            let spawn_engram_loader = |engram_groups: &mut Vec<(crate::engram::Index, Vec<usize>)>,
                                       group_plans: &mut Vec<Vec<crate::engram::TableStoragePlan>>,
                                       tokens_vec: &[usize]|
             -> Result<EngramBgGuard> {
                let workers = options.embedding_workers();
                let gather_threads = crate::engram::default_gather_threads();
                let mut mapped_files = std::collections::BTreeMap::new();
                let mut direct_files = Vec::new();
                for (index, _) in engram_groups.iter_mut() {
                    for table in &mut index.tables {
                        for plane in table.planes.iter_mut() {
                            for segment in &mut plane.segments {
                                let target = match mapped_files.entry(segment.file) {
                                    std::collections::btree_map::Entry::Occupied(entry) => {
                                        *entry.get()
                                    }
                                    std::collections::btree_map::Entry::Vacant(slot) => {
                                        let next = direct_files.len();
                                        direct_files.push(files.direct_file(segment.file)?);
                                        *slot.insert(next)
                                    }
                                };
                                segment.file = target;
                            }
                        }
                    }
                }
                let bg_loaded_bytes = engram_loaded_bytes.clone();
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let bg_cancel = cancel.clone();
                let groups: Vec<_> = std::mem::take(engram_groups)
                    .into_iter()
                    .zip(std::mem::take(group_plans))
                    .zip(tokens_vec.iter().copied())
                    .collect();
                let group_readers =
                    (crate::engram::MAX_LOAD_READERS / groups.len().max(1)).max(1);
                let loader_budget = std::sync::Arc::new(crate::engram::LoaderBudget::new(
                    crate::engram::MAX_LOAD_READERS,
                ));
                let handle = thread::Builder::new()
                    .name("flare-engram-load".into())
                    .spawn(move || {
                        let direct_files = &direct_files;
                        let loaded_bytes = bg_loaded_bytes.as_ref();
                        let cancel_ref = bg_cancel.as_ref();
                        let budget_ref = loader_budget.as_ref();
                        thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(groups.len());
                            for (position, (((index, ranks), table_plans), tokens)) in
                                groups.into_iter().enumerate()
                            {
                                handles.push(
                                    thread::Builder::new()
                                        .name(format!("flare-engram-rank-{position}"))
                                        .spawn_scoped(scope, move || {
                                            crate::engram::Shared::load_readers_with_plans(
                                                index,
                                                direct_files,
                                                tokens,
                                                &table_plans,
                                                defer_engram_row_cache,
                                                workers,
                                                gather_threads,
                                                embedding_table_resident_scales,
                                                embedding_thp,
                                                group_readers,
                                                Some(budget_ref),
                                                None,
                                                Some(loaded_bytes),
                                                Some(cancel_ref),
                                            )
                                            .map(|prepared| (ranks, tokens, prepared))
                                        })
                                        .map_err(|e| {
                                            invalid(format!("start Engram rank loader: {e}"))
                                        })?,
                                );
                            }
                            let mut loaded = Vec::with_capacity(handles.len());
                            let mut first_err = None;
                            for handle in handles {
                                match handle.join() {
                                    Ok(Ok(item)) => loaded.push(item),
                                    Ok(Err(err)) => {
                                        cancel_ref
                                            .store(true, std::sync::atomic::Ordering::Release);
                                        if first_err.is_none() {
                                            first_err = Some(err);
                                        }
                                    }
                                    Err(_) => {
                                        cancel_ref
                                            .store(true, std::sync::atomic::Ordering::Release);
                                        if first_err.is_none() {
                                            first_err =
                                                Some(invalid("Engram rank loader panicked"));
                                        }
                                    }
                                }
                            }
                            if let Some(err) = first_err {
                                return Err(err);
                            }
                            Ok(loaded)
                        })
                    })
                    .map_err(|e| invalid(format!("start background embedding loader: {e}")))?;
                Ok(EngramBgGuard {
                    handle: Some(handle),
                    cancel,
                })
            };
            let mut engram_loader = EngramBgGuard::none();
            model.check_memory_limit(cores, &prepared, options, &initial, embedding_host_bytes)?;
            model.parallel(cores, files, |rank, core, path| {
                rank.preflight_green_partition(path, core, reserve_codec_partition)
            })?;
            let (
                mut gpu_bytes,
                mut host_bytes,
                mut device_payload_bytes,
                mut host_payload_bytes,
                mut has_peer_allocations,
            ) = (0u64, 0u64, 0u64, 0u64, false);
            for core in cores.iter() {
                for allocation in &core.allocations {
                    let stored = allocation.stored_bytes() as u64;
                    match allocation.memory {
                        Memory::Device => {
                            gpu_bytes += allocation.nbytes as u64;
                            device_payload_bytes = device_payload_bytes.saturating_add(stored);
                        }
                        Memory::MappedHost => {
                            host_bytes += allocation.nbytes as u64;
                            host_payload_bytes = host_payload_bytes.saturating_add(stored);
                        }
                        Memory::Peer => {
                            has_peer_allocations = true;
                        }
                    }
                }
                device_payload_bytes =
                    device_payload_bytes.saturating_add(core.strided_read_bytes_for(Memory::Device));
                host_payload_bytes = host_payload_bytes
                    .saturating_add(core.strided_read_bytes_for(Memory::MappedHost));
            }
            progress.check_cancelled()?;
            let overlap_host_alloc = host_bytes > 0
                && device_payload_bytes > 0
                && model.ranks.iter().any(|rank| !rank.host_vmm);
            let mut reserved_mapped_host: Vec<Option<super::ReservedMappedHostVmas>> =
                (0..devices.len()).map(|_| None).collect();
            // Reservations cover all ranks and must exist before parallel mapping.
            if overlap_host_alloc {
                let phase = progress.phase("Allocate model memory", Some(gpu_bytes));
                model.ranks[0].reserve(&cores[0])?;
                model.parallel(cores, files, |rank, core, _| {
                    rank.allocate_device(core, &phase)
                })?;
                // Claim every fixed `Memory::MappedHost` virtual address range synchronously
                // (without pre-faulting physical pages yet) before spawning any background
                // `mmap(NULL, ...)` loader such as Engram.
                for (rank_idx, (rank, core)) in model.ranks.iter_mut().zip(cores.iter()).enumerate()
                {
                    reserved_mapped_host[rank_idx] =
                        Some(rank.reserve_mapped_host_for_overlap(core)?);
                }
                drop(va_guard.take());
                phase.finish(format!(
                    "{:.1} GiB GPU · {:.1} GiB host (overlapping)",
                    gpu_bytes as f64 / (1u64 << 30) as f64,
                    host_bytes as f64 / (1u64 << 30) as f64,
                ));
            } else {
                let phase = progress.phase("Allocate model memory", Some(gpu_bytes + host_bytes));
                model.ranks[0].reserve(&cores[0])?;
                model.parallel(cores, files, |rank, core, _| {
                    rank.allocate(core, &phase)
                })?;
                drop(va_guard.take());
                phase.finish(format!(
                    "{:.1} GiB GPU · {:.1} GiB host",
                    gpu_bytes as f64 / (1u64 << 30) as f64,
                    host_bytes as f64 / (1u64 << 30) as f64,
                ));
            }
            // Spawn the background Engram loader only after all fixed `Memory::Device` and
            // `Memory::MappedHost` VAs are claimed and unified-DRAM `allocate_device()`
            // headroom checks have completed, while keeping full overlap with device/host
            // payload loading, mapped-host pre-faulting, kernel loading, and graph preparation.
            if has_engram {
                engram_loader =
                    spawn_engram_loader(&mut engram, &mut engram_group_plans, &engram_tokens)?;
            }
            if let Some(pool) = &options.prefix_cache.pool {
                let phase = progress.phase("Reach prefix cache pool", None);
                pool.reach(flare_selene::pool::STARTUP_WAIT)?;
                phase.finish("manager reached");
            }
            progress.check_cancelled()?;
            let device_plans: Vec<super::payload::DeviceLoadPlan> = model
                .ranks
                .iter()
                .zip(cores.iter())
                .map(|(rank, core)| rank.collect_device_payload_plan(files, core, devices.len()))
                .collect::<Result<Vec<_>>>()?;
            let device_planned_bytes: u64 = device_plans
                .iter()
                .map(super::payload::DeviceLoadPlan::planned_bytes)
                .sum();
            let mut actual_payload_bytes = device_planned_bytes.saturating_add(host_payload_bytes);
            let load_phase = progress.phase("Load weights", Some(actual_payload_bytes));
            load_phase.advance_bytes(0);
            let mut pending_registrations: Vec<super::PendingHostRegistration> = (0..devices.len())
                .map(|_| super::PendingHostRegistration::default())
                .collect();
            if overlap_host_alloc {
                let collected = std::sync::Mutex::new(
                    (0..devices.len())
                        .map(|_| Option::<super::PendingHostRegistration>::None)
                        .collect::<Vec<_>>(),
                );
                let reserved_slots = std::sync::Mutex::new(reserved_mapped_host);
                let device_plans_ref = &device_plans;
                model.parallel(cores, files, |rank, core, path| {
                    let reserved = reserved_slots
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())[rank.rank]
                        .take()
                        .unwrap_or_default();
                    let pending = rank.load_device_overlapping_mapped_host(
                        path.path(),
                        core,
                        &load_phase,
                        devices.len(),
                        &device_plans_ref[rank.rank],
                        reserved,
                    )?;
                    collected
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())[rank.rank] =
                        Some(pending);
                    Ok(())
                })?;
                pending_registrations = collected
                    .into_inner()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .into_iter()
                    .map(|p| p.unwrap_or_default())
                    .collect();
            } else if device_planned_bytes > 0 {
                let device_plans_ref = &device_plans;
                model.parallel(cores, files, |rank, core, path| {
                    let peer_tables = rank.load_device_plan(
                        path.path(),
                        core,
                        &load_phase,
                        &device_plans_ref[rank.rank],
                    )?;
                    rank.record_peer_tables(peer_tables);
                    Ok(())
                })?;
            }
            // A changing embedding staging size, shared DRAM, or coordinated prefix-pool
            // registration can change the budget between catalogs. Those paths size a cold load.
            let progressive = active > 1
                && options.max_concurrency.is_none()
                && options.pool_vram_limit.is_none()
                && !options.prefix_cache.enabled()
                && model.cluster().is_none()
                && model.ranks.len() == 1
                && !model.ranks[0].integrated
                && super::selection::fixed_batch_staging(
                    cores[0].execution.as_ref().unwrap(),
                    &prepared,
                    engram_tokens.first().copied(),
                );
            type LoadedEngramGroups = Vec<(Vec<usize>, usize, crate::engram::PreparedReaders)>;
            let attach_engram_groups = |model: &mut Self,
                                        loaded_groups: LoadedEngramGroups,
                                        phase: crate::startup::Phase|
             -> Result<()> {
                let deferred_group_count = loaded_groups
                    .iter()
                    .filter(|(_, _, prepared)| prepared.has_deferred_caches())
                    .count();
                let loaded_groups = if deferred_group_count > 1 {
                    let mut slots: Vec<Option<(Vec<usize>, usize, crate::engram::PreparedReaders)>> =
                        (0..loaded_groups.len()).map(|_| None).collect();
                    let mut tasks: Vec<(
                        usize,
                        Box<
                            dyn FnOnce()
                                    -> std::result::Result<
                                        (Vec<usize>, usize, crate::engram::PreparedReaders),
                                        crate::Error,
                                    >
                                + Send,
                        >,
                    )> = Vec::with_capacity(deferred_group_count);
                    for (group_idx, (ranks, tokens, prepared)) in
                        loaded_groups.into_iter().enumerate()
                    {
                        if prepared.has_deferred_caches() {
                            tasks.push((
                                group_idx,
                                Box::new(move || {
                                    prepared
                                        .materialize_deferred_caches()
                                        .map(|materialized| (ranks, tokens, materialized))
                                }),
                            ));
                        } else {
                            slots[group_idx] = Some((ranks, tokens, prepared));
                        }
                    }
                    for (group_idx, group) in crate::engram::run_scoped_indexed(
                        "flare-engram-cache-group",
                        "Engram cache allocator",
                        None,
                        tasks,
                    )? {
                        slots[group_idx] = Some(group);
                    }
                    slots
                        .into_iter()
                        .map(|slot| slot.expect("every Engram group slot populated"))
                        .collect()
                } else {
                    loaded_groups
                };
                let mut bindings = Vec::new();
                // Reserve CPU 0 for OS IRQs and CPUs 1..=devices.len() as headroom for rank
                // execution threads; each Engram worker receives a disjoint CPU slot when
                // sufficient allowed CPUs are available.
                let mut next_engram_cpu = 1 + devices.len();
                for (ranks, tokens, prepared) in loaded_groups {
                    let first = ranks[0];
                    let pin_cpu_base = next_engram_cpu;
                    let shared = crate::engram::Shared::attach_readers(
                        prepared,
                        ranks.len(),
                        tokens,
                        model.ranks[first].context as usize,
                        devices[first],
                        Some(pin_cpu_base),
                        embedding_table_prefetch,
                    )?;
                    next_engram_cpu += shared.worker_count();
                    for (delivery_rank, local) in ranks.into_iter().enumerate() {
                        bindings.push((local, shared.clone(), delivery_rank));
                    }
                }
                bindings.sort_by_key(|(local, _, _)| *local);
                model.engram = bindings
                    .into_iter()
                    .map(|(_, shared, rank)| (shared, rank))
                    .collect();
                let cache_bytes: u64 = model
                    .engram
                    .iter()
                    .filter(|(_, rank)| *rank == 0)
                    .map(|(shared, _)| shared.cache_bytes())
                    .sum();
                phase.finish(format_engram_startup_summary(&EngramStartupSummary {
                    storage: embedding_table_storage,
                    resident_scales: embedding_table_resident_scales,
                    promotion: engram_promotion,
                    resident_bytes,
                    cache_bytes,
                    prefetch_active: embedding_table_prefetch_queue_bytes > 0,
                }));
                Ok(())
            };
            let selected = std::cell::Cell::new(ControlFlow::Break(active));
            let mut deferred_engram_groups: Option<LoadedEngramGroups> = None;
            let prepared = {
                let mut prepare_embeddings =
                    |model: &mut Self, stage_progress: &StartupProgress| -> Result<()> {
                        stage_progress.check_cancelled()?;
                        if !has_engram {
                            return Ok(());
                        }
                        if defer_engram_row_cache {
                            let loaded_groups = if resident_bytes != 0 {
                                let resident_tables = engram_promotion.resident_tables;
                                let total_tables = engram_promotion.total_tables;
                                let phase = stage_progress.phase(
                                    if resident_tables > 0 {
                                        "Load resident embedding tables"
                                    } else {
                                        "Load embedding scales"
                                    },
                                    Some(resident_bytes),
                                );
                                let initial_loaded = engram_loaded_bytes
                                    .load(std::sync::atomic::Ordering::Relaxed);
                                phase.advance_bytes(initial_loaded);
                                let loaded_groups = engram_loader.finish()?;
                                let final_loaded = engram_loaded_bytes
                                    .load(std::sync::atomic::Ordering::Relaxed);
                                phase.advance_bytes(final_loaded.saturating_sub(initial_loaded));
                                phase.finish(if resident_tables > 0 {
                                    if embedding_table_resident_scales {
                                        format!(
                                            "{:.1} GiB · {resident_tables}/{total_tables} tables RAM + scales",
                                            resident_bytes as f64 / (1u64 << 30) as f64
                                        )
                                    } else {
                                        format!(
                                            "{:.1} GiB · {resident_tables}/{total_tables} tables RAM",
                                            resident_bytes as f64 / (1u64 << 30) as f64
                                        )
                                    }
                                } else {
                                    format!(
                                        "{:.1} GiB · RAM scales",
                                        resident_bytes as f64 / (1u64 << 30) as f64
                                    )
                                });
                                loaded_groups
                            } else {
                                engram_loader.finish()?
                            };
                            deferred_engram_groups = Some(loaded_groups);
                            return Ok(());
                        }
                        let progress_total = (resident_bytes != 0).then_some(resident_bytes);
                        let phase =
                            stage_progress.phase("Prepare embedding tables", progress_total);
                        let initial_loaded = if resident_bytes != 0 {
                            let loaded =
                                engram_loaded_bytes.load(std::sync::atomic::Ordering::Relaxed);
                            phase.advance_bytes(loaded);
                            loaded
                        } else {
                            0
                        };
                        let loaded_groups = engram_loader.finish()?;
                        if resident_bytes != 0 {
                            let final_loaded =
                                engram_loaded_bytes.load(std::sync::atomic::Ordering::Relaxed);
                            phase.advance_bytes(final_loaded.saturating_sub(initial_loaded));
                        }
                        attach_engram_groups(model, loaded_groups, phase)
                    };
                let mut prepare_execution =
                    |model: &mut Self, cores: &mut [Core], stage_progress: &StartupProgress| -> Result<()> {
                        if progressive {
                            prepare_embeddings(model, stage_progress)?;
                            selected.set(model.fit_batch_graphs(
                                &mut cores[0],
                                files,
                                stage_progress,
                                active,
                                active == prepared_active,
                                &prepared,
                                options,
                                &initial,
                                embedding_memory,
                            )?);
                        } else {
                            model.prepare_batch_graphs(
                                cores,
                                files,
                                stage_progress,
                                active,
                                codec_gpu_module.as_deref(),
                                reserve_codec_partition,
                                None,
                            )?;
                            prepare_embeddings(model, stage_progress)?;
                        }
                        for rank in &mut model.ranks {
                            rank.functions.clear();
                        }
                        let has_peer_copy_nodes = model
                            .ranks
                            .iter()
                            .any(NativeResources::has_any_peer_copy_graphs);
                        validate_async_transfer_peer_copy_compatibility(has_peer_copy_nodes, cores)?;
                        let has_peer_access_graphs = model
                            .ranks
                            .iter()
                            .any(NativeResources::has_any_peer_access_graphs);
                        let (gate_peer_access, enable_copy_gate) = copy_gate_policy(
                            model.ranks.len(),
                            all_nvlink_p2p(&pci_bus_ids),
                            has_peer_copy_nodes,
                            has_peer_access_graphs,
                        );
                        if gate_peer_access {
                            for rank in &mut model.ranks {
                                rank.set_gate_peer_access(true);
                            }
                        }
                        model.copy_gate = if enable_copy_gate {
                            Some(std::sync::Arc::new(
                                crate::offload::CopyEngineGate::with_background_batch_bytes(
                                    options.prefix_cache_background_batch_bytes,
                                )?,
                            ))
                        } else {
                            if let Some(bytes) = options.prefix_cache_background_batch_bytes {
                                crate::offload::validate_background_batch_bytes(bytes as u64)?;
                            }
                            None
                        };
                        Ok(())
                    };
                let mut prepare_caches = |model: &mut Self,
                                          cores: &mut [Core],
                                          stage_progress: &StartupProgress|
                 -> Result<ControlFlow<PreparedRuntime, usize>> {
                    stage_progress.check_cancelled()?;
                    Files::release_page_cache(files);
                    use super::memory::{CacheSizing, CacheSizingMode};
                    let mut slots = match selected.get() {
                        ControlFlow::Continue(upper) => return Ok(ControlFlow::Continue(upper)),
                        ControlFlow::Break(slots) => slots,
                    };
                    let planned = loop {
                        stage_progress.check_cancelled()?;
                        let mut commit = true;
                        if options.max_concurrency.is_none()
                            && slots > 1
                            && (model.cluster().is_some() || options.prefix_cache.pool.is_some())
                        {
                            let CacheSizing::CandidateFits(local) = model.size_caches(
                                cores,
                                &prepared,
                                stage_progress,
                                slots,
                                CacheSizingMode::Probe {
                                    additional_device_bytes: 0,
                                },
                                agree,
                                options,
                                &initial,
                                embedding_memory,
                            )?
                            else {
                                unreachable!()
                            };
                            commit = match model.cluster() {
                                Some(cluster) => agree.all_ranks_accept(local, cluster.world)?,
                                None => local,
                            };
                        }
                        if commit
                            && let CacheSizing::Allocated(planned) = model.size_caches(
                                cores,
                                &prepared,
                                stage_progress,
                                slots,
                                CacheSizingMode::Allocate,
                                agree,
                                options,
                                &initial,
                                embedding_memory,
                            )?
                        {
                            break planned;
                        }
                        slots -= 1;
                        let mut smaller_catalog = false;
                        for core in cores.iter_mut() {
                            smaller_catalog |= super::selection::reduce_batch_catalog(
                                core,
                                slots,
                                codec_gpu_module.as_deref(),
                            )?;
                        }
                        let reuse =
                            !smaller_catalog && !(commit && options.prefix_cache.pool.is_some());
                        let reuse = match model.cluster() {
                            Some(cluster) => agree.all_ranks_accept(reuse, cluster.world)?,
                            None => reuse,
                        };
                        if !reuse {
                            return Ok(ControlFlow::Continue(slots));
                        }
                    };
                    if slots != prepared_active {
                        model.server_config["max_active"] = slots.into();
                        stage_progress
                            .phase("Select concurrency", None)
                            .finish(format!(
                                "automatic {slots} of {prepared_active} for KV cache"
                            ));
                    }
                    stage_progress.check_cancelled()?;
                    model.prepare_offload(
                        options,
                        stage_progress,
                        slots,
                        planned.offload_host,
                        planned.max_sequence_pages,
                    )?;
                    Ok(ControlFlow::Break(PreparedRuntime {
                        async_transfer_host_caps: planned.async_transfer_host_caps,
                        capacity_publication: planned.capacity_publication,
                    }))
                };
                if host_payload_bytes > 0 {
                // MappedHost weight loading makes zero CUDA calls and writes only into
                // registered 512 MiB windows as `cuMemHostRegister_v2` races ahead of
                // NVMe O_DIRECT. Once registration completes, kernel, graph, and embedding
                // setup finishes before NVMe I/O ends (unless `Memory::Peer` allocations
                // require host-payload peer-table scanning before graph preparation). Cache
                // sizing and host prefix-cache setup also overlap unless an integrated GPU
                // requires host bounce scratch that would shrink sampled `/proc/meminfo` RAM.
                // Negotiated `memory_capacity` counts publish only after host readers join
                // and relocations complete so late host writes cannot overwrite them.
                let gates: Vec<Option<super::payload::RegistrationGate>> = pending_registrations
                    .iter()
                    .map(|pending| {
                        (!pending.is_empty())
                            .then(|| super::payload::RegistrationGate::new(pending.chunk_ends()))
                    })
                    .collect();
                let rank_host_plans: Vec<super::payload::HostLoadPlan> = model
                    .ranks
                    .iter()
                    .zip(cores.iter())
                    .zip(&gates)
                    .map(|((rank, core), gate)| {
                        super::payload::collect_mapped_host_chunks(
                            rank,
                            files,
                            core,
                            devices.len(),
                            gate.as_ref(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let host_planned_bytes: u64 = rank_host_plans
                    .iter()
                    .map(super::payload::HostLoadPlan::planned_bytes)
                    .sum();
                actual_payload_bytes = device_planned_bytes.saturating_add(host_planned_bytes);
                load_phase.set_total(Some(actual_payload_bytes));
                load_phase.advance_bytes(0);
                let overlap_cache_sizing =
                    can_overlap_cache_sizing(any_integrated, &rank_host_plans);
                let rank_peer_intervals: Vec<Vec<(u64, u64)>> = model
                    .ranks
                    .iter()
                    .map(NativeResources::peer_intervals)
                    .collect();
                let rank_alloc_counts: Vec<usize> =
                    cores.iter().map(|core| core.allocations.len()).collect();
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let payload_path = files.path().to_path_buf();
                let pending_slots = std::sync::Mutex::new(
                    pending_registrations
                        .into_iter()
                        .map(Some)
                        .collect::<Vec<_>>(),
                );
                let cancel_ref = &cancel;
                let gates_ref = &gates;
                let peer_intervals_ref = &rank_peer_intervals;
                let alloc_counts_ref = &rank_alloc_counts;
                let mut runtime_state = (&mut model, &mut *cores);
                run_overlapped_host_startup(
                    &mut runtime_state,
                    has_peer_allocations,
                    overlap_cache_sizing,
                    cancel_ref,
                    || {
                        for gate in gates_ref.iter().flatten() {
                            gate.close();
                        }
                    },
                    load_phase,
                    actual_payload_bytes,
                    progress,
                    move |load_phase_ref| {
                        thread::scope(|inner| -> Result<Vec<Vec<usize>>> {
                            let mut workers = Vec::with_capacity(rank_host_plans.len());
                            for (rank_idx, plan) in rank_host_plans.iter().enumerate() {
                                let path = payload_path.as_path();
                                let gate = gates_ref[rank_idx].as_ref();
                                let peer_intervals = peer_intervals_ref[rank_idx].as_slice();
                                let alloc_count = alloc_counts_ref[rank_idx];
                                workers.push(
                                    thread::Builder::new()
                                        .name(format!("flare-host-rank-{rank_idx}"))
                                        .spawn_scoped(inner, move || {
                                            super::payload::load_mapped_host_chunks(
                                                &plan.chunks,
                                                path,
                                                load_phase_ref,
                                                plan.readers,
                                                plan.scratch_slots,
                                                cancel_ref,
                                                gate,
                                                peer_intervals,
                                                alloc_count,
                                            )
                                        })
                                        .map_err(|e| e.to_string())?,
                                );
                            }
                            let mut first_err = None;
                            let mut flagged_per_rank = Vec::with_capacity(workers.len());
                            for worker in workers {
                                match worker.join() {
                                    Ok(Ok(flagged)) => flagged_per_rank.push(flagged),
                                    Ok(Err(error)) => {
                                        cancel_ref
                                            .store(true, std::sync::atomic::Ordering::Release);
                                        for gate in gates_ref.iter().flatten() {
                                            gate.close();
                                        }
                                        if first_err.is_none() {
                                            first_err = Some(error);
                                        }
                                    }
                                    Err(_) => {
                                        cancel_ref
                                            .store(true, std::sync::atomic::Ordering::Release);
                                        for gate in gates_ref.iter().flatten() {
                                            gate.close();
                                        }
                                        if first_err.is_none() {
                                            first_err =
                                                Some(invalid("host payload loader panicked"));
                                        }
                                    }
                                }
                            }
                            if let Some(error) = first_err {
                                return Err(error);
                            }
                            Ok(flagged_per_rank)
                        })
                    },
                    |(model, cores)| {
                        model.parallel(cores, files, |rank, core, _| {
                            let pending = pending_slots.lock().unwrap()[rank.rank]
                                .take()
                                .unwrap_or_default();
                            rank.register_pending_mapped_host(
                                core,
                                pending,
                                gates_ref[rank.rank].as_ref(),
                                cancel_ref,
                            )
                        })
                    },
                    |(model, cores), stage_progress| {
                        prepare_execution(model, cores, stage_progress)
                    },
                    |(model, cores), stage_progress| prepare_caches(model, cores, stage_progress),
                    |(model, cores), host_flagged| {
                        for ((rank, core), flagged) in model
                            .ranks
                            .iter_mut()
                            .zip(cores.iter())
                            .zip(host_flagged)
                        {
                            rank.record_peer_tables(
                                flagged
                                    .into_iter()
                                    .map(|idx| core.allocations[idx].name.clone()),
                            );
                        }
                        model.parallel(cores, files, |rank, core, _| {
                            rank.apply_payload_relocations(core)
                        })?;
                        Files::release_page_cache(files);
                        Ok(())
                    },
                    |(model, _), prepared| {
                        if let ControlFlow::Break(ready) = prepared {
                            model.publish_cache_capacities(&ready.capacity_publication)?;
                        }
                        Ok(())
                    },
                )?
            } else {
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let pending_slots = std::sync::Mutex::new(
                    pending_registrations
                        .into_iter()
                        .map(Some)
                        .collect::<Vec<_>>(),
                );
                model.parallel(cores, files, |rank, core, _| {
                    let pending = pending_slots.lock().unwrap()[rank.rank]
                        .take()
                        .unwrap_or_default();
                    rank.register_pending_mapped_host(core, pending, None, &cancel)
                })?;
                model.parallel(cores, files, |rank, core, _| {
                    rank.apply_payload_relocations(core)
                })?;
                Files::release_page_cache(files);
                load_phase.finish(format!(
                    "{:.1} GiB",
                    actual_payload_bytes as f64 / (1u64 << 30) as f64
                ));
                prepare_execution(&mut model, cores, progress)?;
                let prepared = prepare_caches(&mut model, cores, progress)?;
                if let ControlFlow::Break(ready) = &prepared {
                    model.publish_cache_capacities(&ready.capacity_publication)?;
                }
                prepared
            }
            };
            let prepared = match prepared {
                ControlFlow::Break(ready) => ready,
                ControlFlow::Continue(smaller) => return Ok(ControlFlow::Continue(smaller)),
            };
            progress.check_cancelled()?;
            model.prepare_async_transfers(
                files,
                cores,
                &prepared.async_transfer_host_caps,
                options.pool_ram_limit.is_none(),
                progress,
            )?;
            if let Some(loaded_groups) = deferred_engram_groups.take() {
                let phase = progress.phase("Prepare embedding tables", None);
                attach_engram_groups(&mut model, loaded_groups, phase)?;
            }
            progress.check_cancelled()?;
            model.initialize_vmm_sleep(
                files.path(),
                &cores,
                device_plans,
                &prepared.capacity_publication,
            )?;
            #[cfg(feature = "server")]
            {
                model.preloaded_frontend = frontend_preload.join();
            }
            progress.check_cancelled()?;
            Ok(ControlFlow::Break(()))
        })();
        match result {
            Ok(ControlFlow::Break(())) => {}
            Ok(ControlFlow::Continue(smaller)) => {
                model.teardown()?;
                return Ok(ControlFlow::Continue(smaller));
            }
            Err(error @ crate::Error::Execution(crate::ExecutionError::LoadCancelled)) => {
                model.teardown()?;
                return Err(error);
            }
            Err(error) => return Err(error),
        }
        #[cfg(target_os = "linux")]
        {
            let engram_cache_bytes: u64 = model
                .engram
                .iter()
                .filter(|(_, rank)| *rank == 0)
                .map(|(shared, _)| shared.cache_bytes())
                .sum();
            let any_integrated = model.ranks.iter().any(|rank| rank.integrated);
            if let Some(warning) = super::memory::read_process_vm_swap().and_then(|vm_swap| {
                super::memory::engram_swap_warning(vm_swap, engram_cache_bytes, any_integrated)
            }) {
                eprintln!("{warning}");
            }
        }
        Ok(ControlFlow::Break(model))
    }

    #[cfg(feature = "server")]
    pub(crate) fn take_preloaded_frontend(&mut self) -> Option<crate::server::PreloadedFrontend> {
        self.preloaded_frontend.take()
    }
}

/// Ensures the background frontend preload thread always joins before pinned core file descriptors
/// drop on any error return or unwind.
#[cfg(feature = "server")]
struct FrontendPreloadGuard<T>(Option<thread::JoinHandle<Option<T>>>);

#[cfg(feature = "server")]
impl<T> FrontendPreloadGuard<T> {
    fn new(handle: Option<thread::JoinHandle<Option<T>>>) -> Self {
        Self(handle)
    }

    fn join(mut self) -> Option<T> {
        self.0.take().and_then(|handle| handle.join().ok().flatten())
    }
}

#[cfg(feature = "server")]
impl<T> Drop for FrontendPreloadGuard<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = handle.join();
        }
    }
}

struct PreparedRuntime {
    async_transfer_host_caps: Vec<u64>,
    capacity_publication: super::memory::PendingCapacityPublication,
}

enum OverlapPrepared<C> {
    Deferred,
    ExecutionOnly,
    Complete(C),
}

/// On integrated GPUs, Linux cache sizing samples `/proc/meminfo` and charges
/// any drop against the KV cache budget. Defer cache sizing until host readers
/// join and release their bounce mappings whenever any rank requires scratch.
fn can_overlap_cache_sizing(
    any_integrated: bool,
    host_plans: &[super::payload::HostLoadPlan],
) -> bool {
    !(any_integrated && host_plans.iter().any(|plan| plan.scratch_slots > 0))
}

/// Overlap host-weight loading with registration and eligible runtime setup,
/// then join host readers and run post-load finalization (peer table recording,
/// relocations, page-cache release, and any deferred execution or cache stages)
/// before publishing negotiated cache capacities into `memory_capacity`.
#[allow(clippy::too_many_arguments)]
fn run_overlapped_host_startup<S, H, C>(
    state: &mut S,
    has_peer_allocations: bool,
    overlap_cache_sizing: bool,
    cancel: &std::sync::atomic::AtomicBool,
    on_cancel: impl Fn(),
    load_phase: crate::startup::Phase,
    actual_payload_bytes: u64,
    progress: &StartupProgress,
    run_host_loader: impl FnOnce(&crate::startup::Phase) -> Result<H> + Send,
    register_host: impl FnOnce(&mut S) -> Result<()>,
    mut prepare_execution: impl FnMut(&mut S, &StartupProgress) -> Result<()>,
    mut prepare_caches: impl FnMut(&mut S, &StartupProgress) -> Result<C>,
    on_host_loaded: impl FnOnce(&mut S, H) -> Result<()>,
    publish_capacities: impl FnOnce(&S, &C) -> Result<()>,
) -> Result<C>
where
    H: Send,
{
    let (bg_progress, bg_observation) = progress.background();
    let (host_load_result, runtime_result) = thread::scope(|scope| {
        let load_phase_ref = &load_phase;
        let host_loader = thread::Builder::new()
            .name("flare-host-payload".into())
            .spawn_scoped(scope, move || run_host_loader(load_phase_ref));
        let runtime_result = (|| -> Result<OverlapPrepared<C>> {
            bg_progress.check_cancelled()?;
            register_host(state)?;
            if has_peer_allocations || cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(OverlapPrepared::Deferred);
            }
            prepare_execution(state, &bg_progress)?;
            if overlap_cache_sizing && !cancel.load(std::sync::atomic::Ordering::Acquire) {
                prepare_caches(state, &bg_progress).map(OverlapPrepared::Complete)
            } else {
                Ok(OverlapPrepared::ExecutionOnly)
            }
        })();
        if runtime_result.is_err() {
            cancel.store(true, std::sync::atomic::Ordering::Release);
            on_cancel();
        }
        let host_load_result = match host_loader {
            Ok(handle) => match handle.join() {
                Ok(result) => result,
                Err(_) => Err(invalid("host payload coordinator panicked")),
            },
            Err(error) => Err(error.to_string().into()),
        };
        (host_load_result, runtime_result)
    });
    let (host_output, overlap_state, load_phase) = settle_overlap_results(
        host_load_result,
        runtime_result,
        load_phase,
        actual_payload_bytes,
        progress,
        &bg_observation,
    )?;
    progress.check_cancelled()?;
    on_host_loaded(state, host_output)?;
    load_phase.finish(format!(
        "{:.1} GiB",
        actual_payload_bytes as f64 / (1u64 << 30) as f64
    ));
    let prepared = match overlap_state {
        OverlapPrepared::Complete(prepared) => {
            progress.replay_completed(&bg_observation.completed_phases());
            prepared
        }
        OverlapPrepared::ExecutionOnly => {
            progress.replay_completed(&bg_observation.completed_phases());
            prepare_caches(state, progress)?
        }
        OverlapPrepared::Deferred => {
            prepare_execution(state, progress)?;
            prepare_caches(state, progress)?
        }
    };
    publish_capacities(state, &prepared)?;
    Ok(prepared)
}

/// Reconcile overlapped host-weight loading and background runtime preparation so a preparation
/// failure after successful reads surfaces the failed preparation stage as the final observer
/// update instead of letting the `Load weights` phase drop as failed.
fn settle_overlap_results<T, U>(
    host_load_result: Result<T>,
    runtime_result: Result<U>,
    load_phase: crate::startup::Phase,
    actual_payload_bytes: u64,
    progress: &StartupProgress,
    bg_observation: &crate::startup::StartupObservation,
) -> Result<(T, U, crate::startup::Phase)> {
    let host_flagged = host_load_result?;
    match runtime_result {
        Ok(value) => Ok((host_flagged, value, load_phase)),
        Err(runtime_error) => {
            if let Some(failed) = bg_observation
                .snapshot()
                .filter(|snap| snap.status == crate::startup::StartupStatus::Failed)
            {
                if load_phase.completed() >= actual_payload_bytes {
                    load_phase.finish(format!(
                        "{:.1} GiB",
                        actual_payload_bytes as f64 / (1u64 << 30) as f64
                    ));
                } else {
                    drop(load_phase);
                }
                progress.replay_completed(&bg_observation.completed_phases());
                progress.replay_failed(&failed);
            }
            Err(runtime_error)
        }
    }
}

impl NativeModel {
    pub fn core_envelope_digest(&self) -> [u8; 32] {
        self.core_envelope_digest
    }

    /// Initialize and start any declared `Execution.async_transfers` channels across local ranks
    /// so startup tuning graphs observe populated pool geometry and live copy channels.
    unsafe fn prepare_async_transfers<F: Files>(
        &mut self,
        files: &F,
        cores: &[Core],
        planned_host_caps: &[u64],
        allow_host_pool_stepdown: bool,
        progress: &StartupProgress,
    ) -> Result<()> {
        let total_channels: usize = cores
            .iter()
            .filter_map(|c| c.execution.as_ref())
            .map(|e| e.async_transfers.len())
            .sum();
        if total_channels == 0 {
            return Ok(());
        }
        let phase = progress.phase("Prepare async transfers", None);
        let planned_host_total: u64 = cores
            .iter()
            .enumerate()
            .map(|(idx, core)| {
                let cap = planned_host_caps.get(idx).copied().unwrap_or(0);
                let mut rem = cap;
                let mut rank_host = 0u64;
                if let Some(exec) = core.execution.as_ref() {
                    for ch in &exec.async_transfers {
                        let bytes = crate::async_transfer::resolve_pool_bytes(
                            rem,
                            None,
                            ch.max_host_pool_bytes,
                            2 << 20,
                        );
                        rem = rem.saturating_sub(bytes);
                        rank_host = rank_host.saturating_add(bytes);
                    }
                }
                rank_host
            })
            .sum();
        if planned_host_total > 0 {
            phase.detail(format!(
                "pinning {:.1} GiB host pool",
                planned_host_total as f64 / (1u64 << 30) as f64
            ));
        } else {
            phase.detail("mapping extent table");
        }
        let cluster_rank = self.cluster.as_ref().map(|cluster| cluster.rank);
        let mut total_extent_bytes = 0u64;
        for (idx, (rank, core)) in self.ranks.iter_mut().zip(cores.iter()).enumerate() {
            let planned_cap = planned_host_caps.get(idx).copied().unwrap_or(0);
            let global_rank = cluster_rank.unwrap_or(idx);
            let rank_extents = unsafe {
                rank.prepare_async_transfers(
                    files,
                    core,
                    planned_cap,
                    allow_host_pool_stepdown,
                    global_rank,
                )?
            };
            total_extent_bytes = total_extent_bytes.saturating_add(rank_extents);
        }
        // Start all rank workers concurrently so per-rank fixed I/O buffer registration runs in
        // parallel while guaranteeing every worker reaches `Running` before tuning graphs launch.
        phase.check_cancelled()?;
        phase.detail("starting transfer workers");
        let handles = self.async_transfer_handles();
        let mut first_err: Option<crate::Error> = None;
        std::thread::scope(|scope| {
            let joins: Vec<_> = handles
                .iter()
                .map(|ch| scope.spawn(move || ch.start()))
                .collect();
            for j in joins {
                match j.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        first_err.get_or_insert(err);
                    }
                    Err(_) => {
                        first_err.get_or_insert_with(|| {
                            crate::Error::execution(
                                crate::ExecutionError::Manifest,
                                "async transfer startup thread panicked",
                            )
                        });
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        let (dev_total_mapped, host_total_mapped) = self
            .ranks
            .iter()
            .flat_map(|r| r.async_transfer_snapshots())
            .fold((0u64, 0u64), |(dev, host), s| {
                (dev + s.device_pool_bytes, host + s.host_pool_bytes)
            });
        let tier = if total_extent_bytes == 0 || dev_total_mapped >= total_extent_bytes {
            "VRAM pool resident"
        } else if host_total_mapped >= total_extent_bytes
            || dev_total_mapped.saturating_add(host_total_mapped) >= total_extent_bytes
        {
            "RAM offload"
        } else if host_total_mapped > 0 {
            "RAM + disk offload"
        } else {
            "disk offload"
        };
        phase.finish(format!(
            "{total_channels} channel{} · {:.2} GiB VRAM pool · {:.2} GiB RAM pool · {:.2} GiB extents ({tier})",
            if total_channels == 1 { "" } else { "s" },
            dev_total_mapped as f64 / (1u64 << 30) as f64,
            host_total_mapped as f64 / (1u64 << 30) as f64,
            total_extent_bytes as f64 / (1u64 << 30) as f64,
        ));
        Ok(())
    }

    /// Shared handles to all `AsyncTransfer` channels owned across local ranks for lock-free metrics.
    pub fn async_transfer_handles(
        &self,
    ) -> Vec<std::sync::Arc<crate::async_transfer::AsyncTransferRuntime>> {
        self.ranks
            .iter()
            .flat_map(NativeResources::async_transfer_handles)
            .collect()
    }

    /// Resolve the host prefix store configuration, map and register its
    /// pools, and scan its record directory.
    unsafe fn prepare_offload(
        &mut self,
        options: &LoadOptions,
        progress: &StartupProgress,
        max_active: usize,
        planned_host_budget: Option<u64>,
        max_sequence_pages: Option<NonZeroU64>,
    ) -> Result<()> {
        if !options.prefix_cache.enabled() {
            return Ok(());
        }
        let max_sequence_pages = max_sequence_pages
            .ok_or_else(|| invalid("prefix cache offload requires a KV cache"))?;
        let phase = progress.phase("Prepare host prefix cache", None);
        let identity = offload_identity(&self.server_config)?;
        let geometry = self
            .ranks
            .iter()
            .map(|rank| {
                rank.cache_geometry()
                    .cloned()
                    .ok_or_else(|| invalid("rank lacks cache geometry"))
            })
            .collect::<Result<Vec<_>>>()?;
        let contexts: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| (rank.offload_context() as usize, rank.device))
            .collect();
        let contract: crate::model::PreparedContract =
            serde_json::from_value(self.server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        let manifest = self.ranks[0].execution_manifest()?;
        let staging = crate::offload::input_staging_bytes(&contract, |name| {
            manifest
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes as u64)
        })?;
        let shard = self
            .cluster
            .as_ref()
            .map(|cluster| (cluster.rank, cluster.world));
        let integrated = self.ranks.iter().any(|rank| rank.integrated);
        struct PhaseScanObserver(crate::startup::PhaseReporter);
        impl crate::offload::ScanObserver for PhaseScanObserver {
            fn start(&self, label: &str, total: usize) {
                self.0
                    .start_progress(total as u64, format!("{label} (0/{total})"));
            }
            fn advance(&self, label: &str, delta: usize) {
                self.0.advance_progress(delta as u64, |done, total| {
                    format!("{label} ({done}/{total})")
                });
            }
        }
        let reporter = phase.reporter();
        let scan_observer = std::sync::Arc::new(PhaseScanObserver(reporter.clone()));
        let prepared = crate::offload::prepare_with_inputs_budget_with_scan_progress(
            &options.prefix_cache,
            identity,
            geometry,
            contexts,
            crate::offload::PrepareInputs {
                max_active,
                input_staging: staging,
                shard,
                integrated,
                max_sequence_pages: Some(max_sequence_pages),
            },
            planned_host_budget,
            |step| reporter.step(step),
            Some(scan_observer),
        )?;
        phase.finish(self.attach_offload(prepared)?);
        Ok(())
    }

    fn attach_offload(&mut self, prepared: crate::offload::Preparation) -> Result<String> {
        let copiers = crate::offload::transfer::Copiers::with_shared_gpu_codecs(
            self.gpu_codec_cubins.clone(),
            self.gpu_codecs.shared(),
            self.copy_gate.clone(),
        );
        Ok(self.offload.attach(prepared, &copiers)?)
    }

    pub fn copy_gate(&self) -> Option<std::sync::Arc<crate::offload::CopyEngineGate>> {
        self.copy_gate.clone()
    }

    fn parallel<F: super::payload::Files>(
        &mut self,
        cores: &[Core],
        archive: &F,
        operation: impl Fn(&mut NativeResources, &Core, &F) -> Result<()> + Sync,
    ) -> Result<()> {
        thread::scope(|scope| {
            let mut workers = Vec::new();
            for (index, (rank, core)) in self.ranks.iter_mut().zip(cores).enumerate() {
                let operation = &operation;
                workers.push(
                    thread::Builder::new()
                        .name(format!("flare-load-{index}"))
                        .spawn_scoped(scope, move || {
                            operation(rank, core, archive)
                                .map_err(|error| match error {
                                    crate::Error::Execution(crate::ExecutionError::LoadCancelled) => error,
                                    crate::Error::Execution(crate::ExecutionError::Driver(mut cuda)) => {
                                        cuda.operation = format!("rank {index}: {}", cuda.operation);
                                        crate::ExecutionError::Driver(cuda).into()
                                    }
                                    error => invalid(format!("rank {index}: {error}")),
                                })
                        })
                        .map_err(|error| error.to_string())?,
                );
            }
            // Join every rank before any error can release shared reservations.
            let results: Vec<_> = workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(invalid("rank loader panicked")))
                })
                .collect();
            results.into_iter().collect()
        })
    }

    pub fn manifests(&self) -> Result<Vec<ExecutionManifest>> {
        let contract: Option<crate::model::PreparedContract> = self
            .server_config
            .get("model_contract")
            .map(|value| {
                serde_json::from_value(value.clone())
                    .map_err(|error| invalid(format!("invalid prepared storage contract: {error}")))
            })
            .transpose()?;
        self.ranks
            .iter()
            .enumerate()
            .map(|(index, rank)| {
                let mut manifest = rank.execution_manifest()?;
                if let Some(contract) = &contract {
                    manifest.bind_video_outputs(contract)?;
                    manifest.bind_audio_outputs(contract);
                }
                manifest.copy_gate = self.copy_gate.clone();
                manifest.offload = self.offload.binding(index).map(|b| {
                    crate::offload::Binding::new(
                        b,
                        self.gpu_codec_cubins.clone(),
                        self.copy_gate.clone(),
                        self.gpu_codecs.clone(),
                    )
                });
                if let Some((shared, delivery_rank)) = self.engram.get(index) {
                    let events = shared
                        .index
                        .tables
                        .iter()
                        .map(|t| {
                            rank.events
                                .get(&t.event)
                                .map(|event| *event as usize)
                                .ok_or_else(|| invalid("Engram readiness event missing"))
                        })
                        .collect::<Result<_>>()?;
                    manifest.engram = Some(crate::engram::Binding {
                        shared: shared.clone(),
                        rank: *delivery_rank,
                        events,
                    });
                }
                Ok(manifest)
            })
            .collect()
    }

    pub fn server_config(&self) -> &serde_json::Value {
        &self.server_config
    }

    /// This file's rank of a multi-host model, or None when every rank is local.
    pub fn cluster(&self) -> Option<&ClusterRank> {
        self.cluster.as_ref()
    }

    /// The host prefix store this process prepared, before the model worker opens it.
    pub fn offload(&self) -> Option<&crate::offload::Shared> {
        self.offload.shared()
    }

    /// Embedded per-rank GPU KV codec cubins loaded when `--lossless-kv-compression gpu` is active.
    pub fn gpu_codec_cubins(&self) -> &[std::sync::Arc<Vec<u8>>] {
        &self.gpu_codec_cubins
    }

    /// Weak handle tracking this process's live GPU KV codec workspaces across VMM sleep/wake.
    pub fn gpu_codecs(&self) -> crate::offload::GpuCodecSleepHandle {
        self.gpu_codecs.clone()
    }

    /// Build per-rank VMM sleep state and retain direct-I/O level-2 reload metadata.
    fn initialize_vmm_sleep(
        &mut self,
        source_path: &std::path::Path,
        cores: &[Core],
        device_plans: Vec<super::payload::DeviceLoadPlan>,
        capacity_publication: &super::memory::PendingCapacityPublication,
    ) -> Result<()> {
        for (idx, ((rank, core), mut device_plan)) in self
            .ranks
            .iter_mut()
            .zip(cores.iter())
            .zip(device_plans.into_iter())
            .enumerate()
        {
            device_plan.rebind_to_direct()?;
            let roce_counters = self
                .roce
                .get(idx)
                .and_then(Option::as_ref)
                .map(|spec| (spec.counters_address, spec.counters_bytes));
            let mut pinned = HashSet::new();
            let mut zero_on_level2 = HashSet::new();
            let mut relocations = Vec::new();
            let device_pool_allocations =
                collect_device_pool_allocations(core, rank.execution.as_ref());
            let (mut payload_backed, tuning_output_spans, wake_tuning_graphs) =
                if let Some(exec) = rank.execution.as_ref() {
                    let (payload_backed, tuning_output_spans) = collect_sleep_buffer_metadata(
                        exec,
                        &rank.allocations,
                        &device_pool_allocations,
                    )?;
                    let wake_tuning_graphs = resolve_wake_tuning_graphs(
                        exec,
                        &rank.names,
                        &rank.executables,
                        &rank.allocations,
                    );
                    (payload_backed, tuning_output_spans, wake_tuning_graphs)
                } else {
                    (HashSet::new(), Vec::new(), Vec::new())
                };

            let capacity_target = capacity_publication
                .targets
                .get(idx)
                .copied()
                .map(|addr| (addr, capacity_publication.values));

            for allocation in &core.allocations {
                if !matches!(allocation.memory, Memory::Device) {
                    continue;
                }
                let Some(storage) = rank.allocations.get(&allocation.name) else {
                    continue;
                };
                if storage.nbytes == 0 {
                    continue;
                }
                if let Some((c_addr, c_bytes)) = roce_counters
                    && super::sleep::range_overlaps(
                        storage.address,
                        storage.nbytes as u64,
                        c_addr,
                        c_bytes,
                    )
                {
                    pinned.insert(allocation.name.clone());
                }
                if device_pool_allocations.contains(&allocation.name) {
                    // Reloadable DEVICE_POOL slabs are rebuilt from scratch by tuning_graphs on
                    // wake; never back them up to host RAM on level-1 sleep and always zero fresh
                    // backing on wake.
                    zero_on_level2.insert(allocation.name.clone());
                    continue;
                }
                let stored = allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name));
                if stored > 0 || !allocation.relocations.is_empty() {
                    payload_backed.insert(allocation.name.clone());
                }
                if stored < storage.nbytes {
                    zero_on_level2.insert(allocation.name.clone());
                }
                for reloc in &allocation.relocations {
                    let target_storage = &rank.allocations[&reloc.target.allocation];
                    relocations.push(super::sleep::ResolvedDeviceRelocation {
                        destination_address: storage.address + reloc.offset as u64,
                        target_address: target_storage.address + reloc.target.offset as u64,
                        kind: reloc.kind,
                    });
                }
            }

            let reload_plan = super::sleep::DeviceReloadPlan {
                source_path: source_path.to_path_buf(),
                device_plan,
                relocations,
                capacity_target,
                tuning_output_spans,
            };
            let vmm = super::sleep::RankVmmState::from_rank(
                rank,
                self.cluster.is_some(),
                &pinned,
                &payload_backed,
                &zero_on_level2,
                wake_tuning_graphs,
                Some(reload_plan),
            );
            rank.vmm_sleep = Some(std::sync::Arc::new(std::sync::Mutex::new(vmm)));
        }
        Ok(())
    }

    /// Return a domain-agnostic VMM sleep/wake controller bound weakly to this model's ranks.
    pub fn sleep_controller(&self) -> std::sync::Arc<dyn crate::execution::SleepController> {
        let ranks = self
            .ranks
            .iter()
            .filter_map(|rank| rank.vmm_sleep.as_ref().map(std::sync::Arc::downgrade))
            .collect();
        super::sleep::ModelSleepController::new_with_codecs(
            ranks,
            Some(std::sync::Arc::new(self.gpu_codecs.clone())),
        )
    }

    /// The RoCE transport local rank `rank` launches, if any.
    pub fn roce(&self, rank: usize) -> Option<&RoceSpec> {
        self.roce.get(rank).and_then(Option::as_ref)
    }
}

/// Collect all reloadable `DEVICE_POOL` allocation names declared either by
/// `Execution.async_transfers[*].device_pool` or by `Capacity::DevicePool` runtime sizing.
fn collect_device_pool_allocations(
    core: &Core,
    execution: Option<&super::protobuf::wire::Execution>,
) -> HashSet<String> {
    let mut pools: HashSet<String> = execution
        .map(|exec| {
            exec.async_transfers
                .iter()
                .map(|ch| ch.device_pool.clone())
                .collect()
        })
        .unwrap_or_default();
    for allocation in &core.allocations {
        if matches!(allocation.memory, Memory::Device)
            && allocation.sizing.as_ref().is_some_and(|s| {
                s.capacity == super::protobuf::wire::Capacity::DevicePool as i32
            })
        {
            pools.insert(allocation.name.clone());
        }
    }
    pools
}

/// Collect device allocations backed by `memory_capacity` or startup tuning outputs, together
/// with tuning output byte spans, excluding reloadable `DEVICE_POOL` slabs from both sets so
/// neither level-1 nor level-2 sleep copies pool bytes into host backups or restores stale bytes
/// over zeroed pools on wake.
fn collect_sleep_buffer_metadata(
    exec: &super::protobuf::wire::Execution,
    allocations: &std::collections::HashMap<String, super::Storage>,
    device_pool_allocations: &HashSet<String>,
) -> Result<(HashSet<String>, Vec<(u64, usize)>)> {
    let mut payload_backed = HashSet::new();
    let mut tuning_output_spans = Vec::new();
    let tuning_output_names: HashSet<&str> = exec
        .tuning_graphs
        .iter()
        .flat_map(|g| g.outputs.iter().map(String::as_str))
        .collect();
    for buffer in &exec.buffers {
        let Some(reference) = buffer.reference.as_ref() else {
            continue;
        };
        if device_pool_allocations.contains(&reference.allocation) {
            continue;
        }
        let Some(storage) = allocations.get(&reference.allocation) else {
            continue;
        };
        if !matches!(storage.memory, Memory::Device) {
            continue;
        }
        if buffer.name == "memory_capacity" {
            payload_backed.insert(reference.allocation.clone());
        }
        if tuning_output_names.contains(buffer.name.as_str()) {
            payload_backed.insert(reference.allocation.clone());
            let nbytes = super::protobuf::size(buffer.nbytes)?;
            let offset = super::protobuf::size(reference.offset)?;
            if nbytes > 0 && offset.saturating_add(nbytes) <= storage.nbytes {
                tuning_output_spans.push((storage.address + offset as u64, nbytes));
            }
        }
    }
    Ok((payload_backed, tuning_output_spans))
}

/// Resolve referenced startup tuning graphs for post-wake replay when a core declares
/// `Execution.async_transfers`. Non-async cores return empty immediately, and any unresolvable
/// referenced tuning graph returns empty all-or-nothing without failing model load so serving
/// stays unaffected and only `POST /v1/sleep` rejects with `AdmissionError::Feature`.
fn resolve_wake_tuning_graphs(
    exec: &super::protobuf::wire::Execution,
    names: &[String],
    executables: &[super::driver::Handle],
    allocations: &std::collections::HashMap<String, super::Storage>,
) -> Vec<super::sleep::WakeTuningGraph> {
    if exec.async_transfers.is_empty() {
        return Vec::new();
    }
    let referenced_tuners: HashSet<&str> = exec
        .graphs
        .iter()
        .flat_map(|g| g.tuned_bindings.iter().map(|b| b.tuning_graph.as_str()))
        .collect();
    let mut wake_tuning_graphs = Vec::new();
    for graph in &exec.tuning_graphs {
        if !referenced_tuners.contains(graph.name.as_str()) {
            continue;
        }
        let Some(executable) = names
            .iter()
            .position(|n| n == &graph.name)
            .and_then(|idx| executables.get(idx).copied())
        else {
            return Vec::new();
        };
        let Some(status_buf) = exec.buffers.iter().find(|b| b.name == graph.status_buffer) else {
            return Vec::new();
        };
        let Some(reference) = status_buf.reference.as_ref() else {
            return Vec::new();
        };
        let Some(storage) = allocations.get(&reference.allocation) else {
            return Vec::new();
        };
        if !matches!(storage.memory, Memory::Device | Memory::MappedHost) {
            return Vec::new();
        }
        let Some(nbytes) = usize::try_from(status_buf.nbytes).ok() else {
            return Vec::new();
        };
        let Some(offset) = usize::try_from(reference.offset).ok() else {
            return Vec::new();
        };
        if nbytes != 4
            || offset
                .checked_add(nbytes)
                .is_none_or(|end| end > storage.nbytes)
        {
            return Vec::new();
        }
        let Some(status_address) = storage.address.checked_add(offset as u64) else {
            return Vec::new();
        };
        wake_tuning_graphs.push(super::sleep::WakeTuningGraph {
            name: graph.name.clone(),
            executable,
            status_address,
        });
    }
    wake_tuning_graphs
}

/// Three-phase cross-rank teardown barrier:
/// 1. Drain every rank (cancel grammar delivery, stop workers/transfers without short-circuiting,
///    and synchronize contexts) before any rank unmaps peer-accessible `Memory::Device` or
///    `Memory::MappedHost` allocations.
/// 2. Join grammar-delivery and Engram threads and reset host offload while `MappedHost` mailboxes
///    and CUDA contexts remain live, then destroy graphs, modules, and allocations across every
///    rank.
/// 3. Release green contexts, shared VA reservations, and CUDA contexts (rank zero last).
///
/// Returns `false` without executing later phases if any rank fails to confirm drain.
fn teardown_model_ranks<R>(
    ranks: &mut Vec<R>,
    mut drain_rank: impl FnMut(&mut R) -> bool,
    release_host_subsystems: impl FnOnce(&mut [R]),
    mut destroy_rank: impl FnMut(&mut R) -> bool,
    mut release_rank_context: impl FnMut(R),
) -> bool {
    let mut all_drained = true;
    for rank in ranks.iter_mut().rev() {
        let drained = drain_rank(rank);
        all_drained &= drained;
    }
    if !all_drained {
        return false;
    }
    release_host_subsystems(ranks.as_mut_slice());
    let mut all_destroyed = true;
    for rank in ranks.iter_mut().rev() {
        let destroyed = destroy_rank(rank);
        all_destroyed &= destroyed;
    }
    if !all_destroyed {
        return false;
    }
    while let Some(rank) = ranks.pop() {
        release_rank_context(rank);
    }
    true
}

impl NativeModel {
    pub(crate) fn teardown(&mut self) -> Result<()> {
        let engram = &mut self.engram;
        let offload = &mut self.offload;
        let completed = teardown_model_ranks(
            &mut self.ranks,
            NativeResources::drain_execution_context,
            |ranks| {
                // Join background grammar-delivery and Engram reader threads and tear down host
                // prefix offload while `MappedHost` mailboxes and CUDA contexts remain live on
                // every rank.
                for rank in ranks.iter_mut().rev() {
                    rank.release_grammar_delivery();
                }
                engram.clear();
                offload.reset();
            },
            NativeResources::destroy_execution_resources,
            |mut rank| rank.release_reservations_and_context(),
        );
        if !completed {
            let retained_offload = std::mem::take(&mut self.offload);
            let retained_engram = std::mem::take(&mut self.engram);
            let retained = std::mem::take(&mut self.ranks);
            std::mem::forget(retained_offload);
            std::mem::forget(retained_engram);
            std::mem::forget(retained);
            return Err(crate::Error::execution(
                crate::ExecutionError::Drain,
                "Model cleanup could not confirm GPU drain. Restart Flare before loading another model.",
            ));
        }
        Ok(())
    }
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        if !self.ranks.is_empty() {
            let _ = self.teardown();
        }
    }
}

/// Namespace host records by model and the continuation state maintained by selected graphs.
pub(super) fn offload_identity(config: &serde_json::Value) -> Result<[u8; 32]> {
    let text = config["identity"]
        .as_str()
        .ok_or_else(|| invalid("model core lacks an identity"))?;
    if text.len() != 64 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid("model identity must be 64 hexadecimal characters"));
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid("model identity must be hexadecimal"))?;
    }
    let widths = config["speculative_widths"]
        .as_array()
        .ok_or_else(|| invalid("selected speculative_widths must be an array"))?;
    let state = if widths.is_empty() { 0u8 } else { 1u8 };
    let mut hash = Blake2b::<U32>::new();
    hash.update(b"flare-prefix-state-v1\0");
    hash.update(digest);
    hash.update([state]);
    Ok(hash.finalize().into())
}

/// Validated imports determine access; reader declarations may include unused ranks.
fn actual_peer_readers(
    cores: &[Core],
    peers: &[protobuf::wire::PeerMemory],
) -> Vec<std::collections::HashMap<u64, Vec<usize>>> {
    let mut readers = vec![std::collections::HashMap::new(); cores.len()];
    for peer in peers {
        let owner = peer.owner as usize;
        let actual = cores
            .iter()
            .enumerate()
            .filter_map(|(rank, core)| {
                (rank == owner
                    || core.allocations.iter().any(|allocation| {
                        matches!(allocation.memory, Memory::Peer)
                            && allocation.address == Some(peer.address)
                    }))
                .then_some(rank)
            })
            .collect();
        readers[owner].insert(peer.address, actual);
    }
    readers
}

fn validate_peer_memory(cores: &[Core], peers: &[protobuf::wire::PeerMemory]) -> Result<()> {
    let mut shared = HashSet::new();
    for peer in peers {
        let owner = cores
            .get(peer.owner as usize)
            .ok_or_else(|| invalid("invalid peer-memory owner"))?;
        if !shared.insert(peer.address)
            || !peer.readers.contains(&peer.owner)
            || peer.readers.iter().collect::<HashSet<_>>().len() != peer.readers.len()
            || peer.readers.is_empty()
            || peer.readers.iter().any(|r| *r as usize >= cores.len())
            || !owner.allocations.iter().any(|a| {
                a.address == Some(peer.address)
                    && a.extent() as u64 == peer.nbytes
                    && matches!(a.memory, Memory::Device)
            })
        {
            return Err(invalid(
                "peer memory must name one owned device allocation and valid readers",
            ));
        }
    }
    for (rank, core) in cores.iter().enumerate() {
        for allocation in core
            .allocations
            .iter()
            .filter(|a| matches!(a.memory, Memory::Peer))
        {
            if !peers.iter().any(|peer| {
                peer.owner as usize != rank
                    && Some(peer.address) == allocation.address
                    && peer.nbytes == allocation.nbytes as u64
                    && peer.readers.contains(&(rank as u32))
            }) {
                return Err(invalid(
                    "peer allocation must name another rank's shared memory this rank reads",
                ));
            }
        }
    }
    Ok(())
}

/// Compute the unified-memory KV bytes prioritized ahead of automatic embedding promotion.
///
/// Maps `KvCacheLimit::Memory` to `KvCacheLimit::Concurrency` so unified-memory runs retain
/// `concurrency * max_sequence_tokens + draft_pages` KV priority instead of collapsing `Uncapped`
/// to zero. When `KvCacheLimit::Tokens(_)` fails at `prepared_active` while `max_concurrency` is
/// omitted, retries at `active = 1` (mirroring `size_caches` automatic concurrency step-down); if
/// sizing still fails, reserves `u64::MAX` so doomed runs do not eagerly promote embeddings.
#[allow(clippy::too_many_arguments)]
fn unified_kv_priority_bytes(
    cores: &[Core],
    rank_integrated: &[bool],
    kv_cache_limit: KvCacheLimit,
    max_concurrency: Option<usize>,
    prepared_active: usize,
    context_tokens: u64,
    page_tokens: u64,
    draft_page_offset: u64,
) -> u64 {
    if context_tokens == 0 || page_tokens == 0 {
        return 0;
    }
    let active_slots = max_concurrency.unwrap_or(prepared_active) as u64;
    let effective_limit = if kv_cache_limit == KvCacheLimit::Memory {
        KvCacheLimit::Concurrency
    } else {
        kv_cache_limit
    };
    let ceiling = match super::memory::page_ceiling_for_draft(
        effective_limit,
        true,
        context_tokens,
        active_slots,
        page_tokens,
        draft_page_offset,
    ) {
        Ok(Some(ceiling)) => ceiling,
        Err(_)
            if max_concurrency.is_none()
                && matches!(effective_limit, KvCacheLimit::Tokens(_)) =>
        {
            match super::memory::page_ceiling_for_draft(
                effective_limit,
                true,
                context_tokens,
                1,
                page_tokens,
                draft_page_offset,
            ) {
                Ok(Some(ceiling)) => ceiling,
                _ => return u64::MAX,
            }
        }
        _ => return u64::MAX,
    };
    let target_pages = ceiling.maximum;
    cores
        .iter()
        .zip(rank_integrated)
        .filter(|(_, integrated)| **integrated)
        .try_fold(0u64, |acc, (core, _)| {
            let extent = core
                .allocations
                .iter()
                .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
                .map(|s| s.maximum)
                .min()
                .unwrap_or(0);
            let pages = target_pages.min(extent);
            let bytes = if pages > 0 {
                super::memory::bytes(core, 1, pages)?
            } else {
                0
            };
            Ok::<u64, crate::Error>(acc.saturating_add(bytes))
        })
        .unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_search_finds_exact_interior_counts_without_linear_probes() {
        for first in [1, 3, 9] {
            for boundary in 0..=32 {
                let mut probes = 0;
                let best = highest_fitting_slots(first, 32, |n| {
                    assert!((first..=32).contains(&n));
                    probes += 1;
                    Ok(n <= boundary)
                })
                .unwrap();
                assert_eq!(best, (boundary >= first).then_some(boundary));
                assert!(probes <= 6);
            }
        }
    }

    use protobuf::wire;

    #[test]
    fn actual_imports_preserve_tp16_static_access_and_scope_dcp_cache_access() {
        for group_size in [8, 16] {
            for overdeclared in [false, true] {
                let address = |owner: usize, dynamic: bool| {
                    0x200000000000 + ((owner * 2 + usize::from(dynamic)) as u64) * (1 << 30)
                };
                let mut peers = Vec::new();
                for owner in 0..16 {
                    for dynamic in [false, true] {
                        peers.push(wire::PeerMemory {
                            owner: owner as u32,
                            address: address(owner, dynamic),
                            nbytes: 8 << 20,
                            readers: (0..16)
                                .filter(|rank| {
                                    overdeclared
                                        || !dynamic
                                        || rank / group_size == owner / group_size
                                })
                                .map(|rank| rank as u32)
                                .collect(),
                        });
                    }
                }
                let cores: Vec<_> = (0..16)
                    .map(|rank| {
                        let allocations = peers
                            .iter()
                            .filter(|peer| {
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                !dynamic || rank / group_size == peer.owner as usize / group_size
                            })
                            .map(|peer| {
                                let owned = peer.owner as usize == rank;
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                wire::Allocation {
                                    name: format!("allocation-{:x}", peer.address),
                                    address: Some(peer.address),
                                    alignment: 2 << 20,
                                    nbytes: if owned && dynamic { 0 } else { peer.nbytes },
                                    memory: if owned {
                                        wire::Memory::Device
                                    } else {
                                        wire::Memory::Peer
                                    } as i32,
                                    sizing: (owned && dynamic).then_some(wire::Sizing {
                                        capacity: 1,
                                        unit_bytes: 2 << 20,
                                        minimum: 0,
                                        maximum: 4,
                                        pin_in_device: false,
                                    }),
                                    ..Default::default()
                                }
                            })
                            .collect();
                        protobuf::decode(wire::BundleIndex {
                            architecture: vec![12, 0],
                            context: Some(Default::default()),
                            allocations,
                            ..Default::default()
                        })
                        .unwrap()
                    })
                    .collect();
                validate_peer_memory(&cores, &peers).unwrap();
                let actual = actual_peer_readers(&cores, &peers);
                for owner in 0..16 {
                    assert_eq!(actual[owner].len(), 2);
                    assert_eq!(
                        actual[owner][&address(owner, false)],
                        (0..16).collect::<Vec<_>>()
                    );
                    let first = owner / group_size * group_size;
                    assert_eq!(
                        actual[owner][&address(owner, true)],
                        (first..first + group_size).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn disabled_offload_needs_no_model_metadata_or_cuda_resources() {
        let progress = StartupProgress::silent();
        let mut model = NativeModel {
            _core_files: Vec::new(),
            ranks: Vec::new(),
            server_config: serde_json::Value::Null,
            core_envelope_digest: [0; 32],
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            cluster: None,
            roce: Vec::new(),
            gpu_codec_cubins: Vec::new(),
            gpu_codecs: crate::offload::GpuCodecSleepHandle::default(),
            #[cfg(feature = "server")]
            preloaded_frontend: None,
        };
        for prefix_cache in [
            crate::offload::PrefixCacheOffload::default(),
            crate::offload::PrefixCacheOffload {
                compression: Default::default(),
                memory_bytes: Some(0),
                disk: Some("unopened-prefix-cache".into()),
                disk_limit: Some(0),
                drain_on_shutdown: Default::default(),
                max_age: std::time::Duration::ZERO,
                pool: None,
            },
        ] {
            let options = LoadOptions {
                prefix_cache,
                ..Default::default()
            };
            unsafe {
                model.prepare_offload(&options, &progress, 1, None, Some(NonZeroU64::MIN)).unwrap();
            }
            assert!(model.offload.shared().is_none());
        }
        let options = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(1 << 30),
                ..Default::default()
            },
            ..Default::default()
        };
        let error =
            unsafe { model.prepare_offload(&options, &progress, 1, None, Some(NonZeroU64::MIN)) }.unwrap_err();
        assert!(error.to_string().contains("lacks an identity"));
    }

    #[test]
    fn peer_ownership_covers_virtual_extents_before_cache_backing() {
        let address = 0x200000000000;
        for dynamic in [false, true] {
            let extent = if dynamic { 8 << 20 } else { 2 << 20 };
            let allocation = wire::Allocation {
                name: "cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: if dynamic { 0 } else { extent },
                sizing: dynamic.then_some(wire::Sizing {
                    capacity: 1,
                    unit_bytes: 2 << 20,
                    minimum: 0,
                    maximum: 4,
                    pin_in_device: false,
                }),
                ..Default::default()
            };
            let import = wire::Allocation {
                name: "peer-cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: extent,
                memory: wire::Memory::Peer as i32,
                ..Default::default()
            };
            let cores: Vec<_> = [allocation, import]
                .into_iter()
                .map(|allocation| {
                    protobuf::decode(wire::BundleIndex {
                        architecture: vec![12, 0],
                        context: Some(Default::default()),
                        allocations: vec![allocation],
                        ..Default::default()
                    })
                    .unwrap()
                })
                .collect();
            let mut peers = vec![wire::PeerMemory {
                owner: 0,
                address,
                nbytes: extent,
                readers: vec![0, 1],
            }];
            validate_peer_memory(&cores, &peers).unwrap();
            assert_eq!(actual_peer_readers(&cores, &peers)[0][&address], [0, 1]);
            peers[0].nbytes /= 2;
            assert!(validate_peer_memory(&cores, &peers).is_err());
            peers[0].nbytes = extent;
            peers[0].readers.pop();
            assert!(validate_peer_memory(&cores, &peers).is_err());
            let owner_only = &cores[..1];
            validate_peer_memory(owner_only, &peers).unwrap();
            assert_eq!(actual_peer_readers(owner_only, &peers)[0][&address], [0]);
        }
    }

    #[test]
    fn async_transfers_reject_peer_copy_graphs_at_load_time() {
        let make_core = |with_xfer: bool| {
            let mut core = protobuf::decode(wire::BundleIndex {
                architecture: vec![12, 0],
                context: Some(Default::default()),
                ..Default::default()
            })
            .unwrap();
            if with_xfer {
                core.execution = Some(wire::Execution {
                    async_transfers: vec![wire::AsyncTransfer {
                        name: "experts".into(),
                        device_pool: "pool".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                });
            }
            core
        };

        // Peer-copy graphs + async_transfers must fail fast.
        let err = validate_async_transfer_peer_copy_compatibility(
            true,
            &[make_core(false), make_core(true)],
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("CopyEngineGate"),
            "unexpected error: {err}"
        );

        // Non-peer-copy graphs (single-GPU, NVLink SM P2P, or RoCE) + async_transfers succeed.
        validate_async_transfer_peer_copy_compatibility(false, &[make_core(true)]).unwrap();
        // Peer-copy graphs without async_transfers succeed.
        validate_async_transfer_peer_copy_compatibility(true, &[make_core(false)]).unwrap();
    }

    #[test]
    fn copy_gate_policy_gates_pcie_kernel_peer_access_without_blocking_nvlink_or_single_rank() {
        // Single-host PCIe TP>=2 with kernel-only Memory::Peer access (no Node::Copy(Peer))
        // must enable CopyEngineGate and gate all peer-access graphs.
        assert_eq!(copy_gate_policy(4, false, false, true), (true, true));
        // Single-host PCIe TP>=2 with both Node::Copy(Peer) and kernel peer access.
        assert_eq!(copy_gate_policy(4, false, true, true), (true, true));
        // Single-host PCIe TP>=2 with no peer-touching graphs does not enable the gate.
        assert_eq!(copy_gate_policy(4, false, false, false), (true, false));
        // All-NVLink TP>=2 with SM kernel P2P (no Node::Copy(Peer)) skips PCIe gating.
        assert_eq!(copy_gate_policy(4, true, false, true), (false, false));
        // All-NVLink TP>=2 with explicit Node::Copy(Peer) still gates those copy graphs.
        assert_eq!(copy_gate_policy(4, true, true, true), (false, true));
        // Single-rank / multi-host RoCE rank does not enable PCIe peer-access gating.
        assert_eq!(copy_gate_policy(1, false, false, false), (false, false));
    }

    #[test]
    fn teardown_model_ranks_enforces_three_phase_cross_rank_barrier() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                true
            },
            |ranks| {
                for rank in ranks.iter().rev() {
                    events.borrow_mut().push(format!("release-grammar-{rank}"));
                }
                events.borrow_mut().push("host-subsystems".into());
            },
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(ok);
        assert!(ranks.is_empty());
        assert_eq!(
            events.into_inner(),
            vec![
                "drain-3",
                "drain-2",
                "drain-1",
                "drain-0",
                "release-grammar-3",
                "release-grammar-2",
                "release-grammar-1",
                "release-grammar-0",
                "host-subsystems",
                "destroy-3",
                "destroy-2",
                "destroy-1",
                "destroy-0",
                "release-ctx-3",
                "release-ctx-2",
                "release-ctx-1",
                "release-ctx-0",
            ]
        );
    }

    #[test]
    fn teardown_model_ranks_drains_all_ranks_and_retains_resources_on_failed_drain() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                *rank != 2
            },
            |_| events.borrow_mut().push("host-subsystems".into()),
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(!ok);
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        // Every rank still attempts Phase 1 drain without short-circuiting, while Phases 2 and 3
        // are skipped so P2P Device memory, MappedHost mailboxes, and Engram/offload stay live.
        assert_eq!(
            events.into_inner(),
            vec!["drain-3", "drain-2", "drain-1", "drain-0"]
        );
    }
}

/// Verified identity of an authorized core, taken from signed metadata only.
///
/// Distribution uses this to place a core by its actual model, hardware, and
/// tensor-parallel deployment rather than by file names or unverified claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreIdentity {
    /// Signed model identity, e.g. `deepseek-v4.1-flash`.
    pub model: String,
    /// Signed hardware identity when the core records one.
    pub hardware: String,
    /// Selected deployment's tensor-parallel size.
    pub tensor_parallel: u32,
    /// Selected deployment's compute capabilities as `[major, minor]`.
    pub architecture: Vec<i32>,
    /// `true` when the core uses the payload format.
    pub payload_format: bool,
    /// Signed multi-host topology, when the core declares a cluster.
    pub cluster: Option<ClusterIdentity>,
}

/// Signed cluster topology of a prepared deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterIdentity {
    pub world: u32,
    pub export: String,
}

/// Identity of an authenticated legacy model index.
///
/// Only signed index fields are read: the contract's model id, the rank count as
/// the tensor-parallel size, and the first rank's compute capability. Legacy
/// cores carry no separate hardware identity, so the field stays empty rather
/// than borrowing the core identity string.
pub(crate) fn legacy_identity(
    index: &crate::runtime_core::protobuf::wire::ModelIndex,
) -> crate::Result<CoreIdentity> {
    let contract = index.contract.as_ref();
    let model = contract
        .map(|contract| contract.model_id.clone())
        .filter(|model| !model.is_empty())
        .ok_or_else(|| crate::Error::from("legacy core has no model identity"))?;
    let architecture = index
        .ranks
        .first()
        .map(|rank| rank.architecture.clone())
        .unwrap_or_default();
    // A copy holding one separately served rank of a multi-host core carries
    // only that rank's bundle, so the signed cluster world size is the deployment's
    // tensor-parallel size. Cores without a cluster keep the rank count.
    let tensor_parallel = match index.cluster.as_ref() {
        Some(cluster) if cluster.world != 0 => cluster.world,
        _ => u32::try_from(index.ranks.len())
            .map_err(|_| crate::Error::from("legacy core rank count overflow"))?,
    };
    Ok(CoreIdentity {
        model,
        hardware: String::new(),
        tensor_parallel,
        architecture,
        payload_format: false,
        cluster: index.cluster.as_ref().map(|cluster| ClusterIdentity {
            world: cluster.world,
            export: cluster.export_id.clone(),
        }),
    })
}

impl AuthorizedCore {
    /// The verified identity of this core's selected deployment.
    pub fn identity(&self) -> crate::Result<CoreIdentity> {
        match &self.kind {
            crate::runtime_core::protection::AuthorizedKind::Payload(core) => {
                let (model, hardware, tensor_parallel, architecture) = core.identity_parts()?;
                Ok(CoreIdentity {
                    model,
                    hardware,
                    tensor_parallel,
                    architecture,
                    payload_format: true,
                    cluster: core.cluster_identity(),
                })
            }
            crate::runtime_core::protection::AuthorizedKind::Legacy { index, .. } => {
                legacy_identity(index)
            }
        }
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::core::{PayloadId, container, export, schema::wire};
    use crate::runtime_core::Publisher;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn published(
        dir: &std::path::Path,
        model: &str,
        hardware: &str,
        tp: u32,
    ) -> (Publisher, Vec<u8>) {
        let payload = b"identity payload".to_vec();
        let id = PayloadId::of(&payload);
        let raw = dir.join("weights.bin");
        std::fs::write(&raw, &payload).unwrap();
        let graph = dir.join("graph.bin");
        std::fs::write(&graph, b"graph-bytes").unwrap();
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Identity".into(),
            namespace: "identity".into(),
            public_key,
            development: false,
        };
        let contract = crate::runtime_core::wire::ServingContract {
            model_id: model.into(),
            served_names: vec!["recipe-alias".into()],
            identity: format!("{model}-{hardware}"),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(crate::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![crate::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: format!("{hardware}-tp{tp}"),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: payload.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: payload.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: model.into(),
                hardware_identity: hardware.into(),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "identity".into(),
                    official_source: "https://huggingface.co/identity/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: format!("{hardware}-tp{tp}"),
                    architecture: vec![12, 0],
                    tensor_parallel: tp,
                    contract: Some(contract),
                    ..Default::default()
                },
                ranks: (0..tp)
                    .map(|index| export::PublishRank {
                        body: wire::RankBody {
                            rank: index,
                            ..rank.clone()
                        },
                        payloads: if index == 0 {
                            vec![export::PublishPayload {
                                role: wire::PayloadRole::Weights,
                                relative: "weights/layer-000.safetensors".into(),
                                tensor: Some(container::COMPANION_TENSOR.into()),
                                source: container::Slice::new(
                                    std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                                    0,
                                    payload.len() as u64,
                                )
                                .unwrap()
                                .into(),
                                id,
                            }]
                        } else {
                            Vec::new()
                        },
                        resources: vec![export::PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph.clone(),
                            nbytes: 11,
                        }],
                    })
                    .collect(),
            }],
            core_id: [21u8; 32],
            public_key,
            accepted: "identity".into(),
            no_weights: false,
        };
        export::publish(&request, &key, export::Destination::Directory(dir)).unwrap();
        let metadata = crate::core::reader::Metadata::open(dir).unwrap();
        (publisher, metadata.envelope)
    }

    #[test]
    fn legacy_identity_reads_the_signed_index_fields() {
        let mut index = crate::runtime_core::protobuf::wire::ModelIndex {
            version: 4,
            ..Default::default()
        };
        index.contract = Some(crate::runtime_core::wire::ServingContract {
            model_id: "qwen3.8-flash".into(),
            identity: "core-identity".into(),
            ..Default::default()
        });
        for (architecture, rank) in [(vec![12, 0], 0u32), (vec![12, 0], 1)] {
            let mut bundle = crate::runtime_core::protobuf::wire::BundleIndex::default();
            bundle.architecture = architecture;
            bundle.execution = None;
            index.ranks.push(bundle);
            let _ = rank;
        }
        // Architecture is recorded per rank's bundle header in the index itself.
        let identity = legacy_identity(&index).unwrap();
        assert_eq!(identity.model, "qwen3.8-flash");
        assert!(!identity.payload_format);
        assert_eq!(identity.tensor_parallel, 2);
        assert!(
            identity.hardware.is_empty(),
            "legacy has no hardware identity"
        );

        // A separately served rank of a multi-host legacy core holds one rank
        // bundle; the signed cluster world size is the deployment's TP.
        let mut single = index.clone();
        single.ranks.truncate(1);
        single.cluster = Some(crate::runtime_core::protobuf::wire::Cluster {
            world: 4,
            export_id: "cluster".into(),
        });
        let identity = legacy_identity(&single).unwrap();
        assert_eq!(identity.tensor_parallel, 4, "single-host copy reported 1");

        // A legacy index without a signed contract model id is rejected, never guessed.
        index.contract = None;
        assert!(legacy_identity(&index).is_err());
    }

    #[test]
    fn payload_identity_comes_from_signed_metadata() {
        let scratch = std::env::temp_dir().join(format!("helios-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let (publisher, _envelope) = published(&scratch, "deepseek-v4.1-flash", "gb202", 2);
        let verified = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            None,
        )
        .unwrap();
        let authorized = verified.authorize("identity", false).unwrap();
        assert_eq!(authorized.model_names().unwrap(), vec!["deepseek-v4.1-flash", "recipe-alias"]);
        let identity = authorized.identity().unwrap();
        assert_eq!(identity.model, "deepseek-v4.1-flash");
        assert_eq!(identity.hardware, "gb202");
        assert_eq!(identity.tensor_parallel, 2);
        assert_eq!(identity.architecture, vec![12, 0]);
        assert!(identity.payload_format);

        // A single served rank of a multi-host deployment still reports the full
        // deployment TP, both before and after authorization.
        let single = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            Some(1),
        )
        .unwrap();
        let before = single.identity().unwrap();
        assert_eq!(before.model, "deepseek-v4.1-flash");
        assert_eq!(before.tensor_parallel, 2);
        assert!(before.cluster.is_none());
        let single = single.authorize("identity", false).unwrap();
        let after = single.identity().unwrap();
        assert_eq!(after.tensor_parallel, 2);
        assert_eq!(
            after,
            CoreIdentity {
                cluster: None,
                ..before
            }
        );
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn persistent_worker_topology_rejects_multi_rank_and_cluster_cores() {
        let worker_core = || Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [10, 3],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(protobuf::wire::Execution {
                persistent_workers: vec![protobuf::wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_loop".into(),
                    stop_flag: Some(protobuf::wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            context: super::super::format::Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
        };
        let plain_core = || Core {
            execution: Some(protobuf::wire::Execution::default()),
            ..worker_core()
        };
        let cluster = ClusterRank {
            world: 2,
            rank: 0,
            export_id: "cluster-export".into(),
        };

        validate_persistent_worker_topology(&[worker_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core(), plain_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core()], Some(&cluster)).unwrap();

        let multi_err = validate_persistent_worker_topology(&[worker_core(), worker_core()], None)
            .unwrap_err()
            .to_string();
        assert!(multi_err.contains("single-rank"), "{multi_err}");

        let cluster_err = validate_persistent_worker_topology(&[worker_core()], Some(&cluster))
            .unwrap_err()
            .to_string();
        assert!(cluster_err.contains("single-rank"), "{cluster_err}");
    }

    #[test]
    fn roce_spec_detects_closed_ring_collectives_from_captured_graphs_at_same_abi() {
        use super::super::format::{Allocation, Function, Graph};

        let make_core = |symbols: &[&str], graph_funcs: &[usize]| Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 1],
            allocations: vec![
                Allocation {
                    name: "host-0".into(),
                    nbytes: 65536,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "device-0".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x2000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            modules: vec![],
            functions: symbols
                .iter()
                .enumerate()
                .map(|(id, sym)| Function {
                    id,
                    module: "m0".into(),
                    symbol: (*sym).into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                })
                .collect(),
            graphs: vec![Graph {
                name: "decode_1".into(),
                flags: 0,
                resource: "g0".into(),
                node_count: 1,
                edge_count: 0,
                functions: graph_funcs.to_vec(),
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: super::super::format::Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
        };
        let wire = || protobuf::wire::RoceTransport {
            proxy_abi: 14,
            world: 4,
            rank: 0,
            region_address: 0x1000_0000,
            region_bytes: 65536,
            counters_address: 0x2000_0000,
            counters_bytes: 4096,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            ctrl_offset: 4096,
            varlen_bytes: 4096,
        };

        let ring2_core = make_core(
            &["kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_ring2_cuteRoceRing2AllReduceLaunch_object_at__0"],
            &[0],
        );
        assert!(roce_spec(wire(), &ring2_core).unwrap().requires_closed_ring_proxy);

        let ring_sg_core = make_core(
            &["kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_ring_scatter_gather_cute_RoceRingScatterGatherLaunch_object_at__0"],
            &[0],
        );
        assert!(roce_spec(wire(), &ring_sg_core).unwrap().requires_closed_ring_proxy);

        let mesh_core = make_core(
            &[
                "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_oneshot_cute_RoceOneshotLaunch_object_at__0",
                "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_twoshot_cute_RoceTwoshotLaunch_object_at__0",
                "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_scatter_gather_cute_RoceScatterGatherLaunch_object_at__0",
            ],
            &[0, 1, 2],
        );
        assert!(!roce_spec(wire(), &mesh_core).unwrap().requires_closed_ring_proxy);

        // An unreferenced closed-ring function not invoked by any captured graph does not trigger.
        let unreferenced_core = make_core(
            &[
                "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_oneshot_cute_RoceOneshotLaunch_object_at__0",
                "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce_ring2_cuteRoceRing2AllReduceLaunch_object_at__0",
            ],
            &[0],
        );
        assert!(!roce_spec(wire(), &unreferenced_core).unwrap().requires_closed_ring_proxy);

        // ABI 15 requires an 8 KiB control page at ctrl_offset, while ABI 14 accepts 4 KiB.
        let mut wire14_edge = wire();
        wire14_edge.ctrl_offset = wire14_edge.region_bytes - 4096;
        assert!(roce_spec(wire14_edge.clone(), &mesh_core).is_ok());

        let mut wire15_too_small = wire14_edge;
        wire15_too_small.proxy_abi = 15;
        assert!(roce_spec(wire15_too_small, &mesh_core).is_err());

        let mut wire15_edge = wire();
        wire15_edge.proxy_abi = 15;
        wire15_edge.ctrl_offset = wire15_edge.region_bytes - 8192;
        assert_eq!(roce_spec(wire15_edge, &mesh_core).unwrap().proxy_abi, 15);
    }

    #[cfg(feature = "server")]
    #[test]
    fn frontend_preload_guard_joins_before_descriptor_owner_drops_on_error() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let worker_finished = Arc::new(AtomicBool::new(false));
        let owner_saw_worker_finished = Arc::new(AtomicBool::new(false));

        struct DescriptorOwner {
            worker_finished: Arc<AtomicBool>,
            saw_finished: Arc<AtomicBool>,
        }
        impl Drop for DescriptorOwner {
            fn drop(&mut self) {
                self.saw_finished
                    .store(self.worker_finished.load(Ordering::Acquire), Ordering::Release);
            }
        }

        let result = (|| -> Result<()> {
            let _owner = DescriptorOwner {
                worker_finished: worker_finished.clone(),
                saw_finished: owner_saw_worker_finished.clone(),
            };
            let flag = worker_finished.clone();
            let _preload = FrontendPreloadGuard::new(Some(thread::spawn(move || {
                thread::sleep(std::time::Duration::from_millis(20));
                flag.store(true, Ordering::Release);
                Some(())
            })));
            Err(invalid("simulated GPU initialization failure"))
        })();

        assert!(result.is_err());
        assert!(worker_finished.load(Ordering::Acquire));
        assert!(
            owner_saw_worker_finished.load(Ordering::Acquire),
            "frontend preload worker must join before pinned descriptor owner drops"
        );
    }

    #[test]
    fn overlap_preparation_failure_preserves_failed_stage_as_final_observer_snapshot() {
        use crate::startup::{StartupStage, StartupStatus};

        let (progress, observation) = StartupProgress::observed();
        let payload_bytes = 64u64 << 20;
        let load_phase = progress.phase("Load weights", Some(payload_bytes));
        load_phase.advance_bytes(payload_bytes);

        let (bg_progress, bg_observation) = StartupProgress::observed();
        {
            let kernels = bg_progress.phase("Prepare kernels", Some(4));
            kernels.advance(4);
            kernels.finish("4 kernels");
            let _exec = bg_progress.phase("Prepare execution", Some(10));
            // Drop `_exec` unfinished to simulate graph preparation failure after kernels succeeded.
        }

        let err = settle_overlap_results::<(), ()>(
            Ok(()),
            Err(invalid("simulated graph preparation failure")),
            load_phase,
            payload_bytes,
            &progress,
            &bg_observation,
        )
        .err()
        .expect("expected preparation failure");
        assert!(err.to_string().contains("graph preparation failure"), "{err}");

        let completed: Vec<StartupStage> = observation
            .completed_phases()
            .into_iter()
            .map(|snap| snap.stage)
            .collect();
        assert_eq!(
            completed,
            vec![StartupStage::LoadWeights, StartupStage::PrepareKernels]
        );
        let final_snap = observation.snapshot().unwrap();
        assert_eq!(final_snap.stage, StartupStage::PrepareExecution);
        assert_eq!(final_snap.status, StartupStatus::Failed);
    }

    #[test]
    fn overlapped_startup_publishes_cache_capacities_after_late_host_payload_read() {
        use std::io::Write as _;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        const BLOCK: usize = 4096;
        let captured_counts: [u64; 2] = [17, 29];
        let negotiated_counts: [u64; 2] = [128, 4096];
        let binding_offset = 64usize;

        let mut page = vec![0xA5u8; BLOCK];
        page[binding_offset..binding_offset + 8]
            .copy_from_slice(&captured_counts[0].to_le_bytes());
        page[binding_offset + 8..binding_offset + 16]
            .copy_from_slice(&captured_counts[1].to_le_bytes());

        let path = std::env::temp_dir().join(format!(
            "helios-capacity-publish-order-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&page).unwrap();
            f.sync_all().unwrap();
        }
        let pinned = Arc::new(std::fs::File::open(&path).unwrap());

        let dst = crate::os::allocate_aligned(BLOCK).unwrap();
        unsafe { std::ptr::write_bytes(dst as *mut u8, 0, BLOCK) };
        let binding_addr = dst as u64 + binding_offset as u64;

        let chunks = vec![super::super::payload::test_mapped_host_chunk(
            pinned,
            0,
            dst as u64,
            BLOCK,
        )];
        let gate = super::super::payload::RegistrationGate::new(vec![dst as u64 + BLOCK as u64]);
        let cancel = AtomicBool::new(false);
        let read_saw_captured_after_join = AtomicBool::new(false);

        let (progress, _) = StartupProgress::observed();
        let load_phase = progress.phase("Load weights", Some(BLOCK as u64));
        let mut state = ();

        let publication = run_overlapped_host_startup(
            &mut state,
            false,
            true,
            &cancel,
            || gate.close(),
            load_phase,
            BLOCK as u64,
            &progress,
            |phase| unsafe {
                super::super::payload::load_mapped_host_chunks(
                    &chunks,
                    &path,
                    phase,
                    1,
                    0,
                    &cancel,
                    Some(&gate),
                    &[],
                    1,
                )
            },
            |_| Ok(()),
            |_, _| Ok(()),
            |_, _| {
                // Release the host reader only after cache setup produces the pending
                // publication, forcing the payload-backed binding page read to finish last.
                let pending = super::super::memory::PendingCapacityPublication {
                    targets: vec![binding_addr],
                    values: negotiated_counts,
                };
                gate.advance();
                Ok(pending)
            },
            |_, _| {
                let mut observed = [0u64; 2];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        binding_addr as *const u8,
                        observed.as_mut_ptr().cast::<u8>(),
                        16,
                    );
                }
                assert_eq!(
                    observed, captured_counts,
                    "host payload read should have written captured counts before publication"
                );
                read_saw_captured_after_join.store(true, Ordering::Release);
                Ok(())
            },
            |_, pending| {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pending.values.as_ptr().cast::<u8>(),
                        pending.targets[0] as *mut u8,
                        16,
                    );
                }
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(publication.values, negotiated_counts);
        assert!(read_saw_captured_after_join.load(Ordering::Acquire));

        let mut final_counts = [0u64; 2];
        unsafe {
            std::ptr::copy_nonoverlapping(
                binding_addr as *const u8,
                final_counts.as_mut_ptr().cast::<u8>(),
                16,
            );
            crate::os::free_aligned(dst, BLOCK);
        }
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            final_counts, negotiated_counts,
            "negotiated counts must survive a payload-backed binding whose host read finishes last"
        );
    }

    #[test]
    fn integrated_scratch_host_load_matches_drained_cache_page_count() {
        use std::io::Write as _;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        use crate::startup::StartupStage;

        const BLOCK: usize = 4096;
        let scratch_footprint = 64u64 << 20;
        let page_bytes = 2u64 << 20;
        let total_ram = 1024u64 << 20;
        let base_free = 512u64 << 20;
        let fixed_model = 256u64 << 20;
        let initial_free = base_free + fixed_model;
        let limit = Some(crate::runtime_core::MemoryLimit::Bytes(512u64 << 20));
        let headroom = 64u64 << 20;

        let negotiated_pages = |reader_active: bool| -> u64 {
            let observed_free = if reader_active {
                base_free.saturating_sub(scratch_footprint)
            } else {
                base_free
            };
            let memory = super::super::memory::MemorySnapshot {
                free: observed_free,
                total: total_ram,
            };
            let loaded = fixed_model.max(initial_free.saturating_sub(memory.free));
            let budget =
                super::super::memory::limited_budget(memory, loaded, limit, headroom, true, 0)
                    .unwrap();
            budget / page_bytes
        };

        let drained_pages = negotiated_pages(false);
        let active_pages = negotiated_pages(true);
        assert!(
            active_pages < drained_pages,
            "active scratch ({active_pages}) must reduce negotiated pages vs drained ({drained_pages})"
        );

        let direct_only_plan = super::super::payload::HostLoadPlan {
            chunks: Vec::new(),
            readers: 4,
            scratch_slots: 0,
        };
        let scratch_plan = super::super::payload::HostLoadPlan {
            chunks: Vec::new(),
            readers: 4,
            scratch_slots: 1,
        };
        assert!(can_overlap_cache_sizing(false, std::slice::from_ref(&scratch_plan)));
        assert!(can_overlap_cache_sizing(true, std::slice::from_ref(&direct_only_plan)));
        assert!(!can_overlap_cache_sizing(true, std::slice::from_ref(&scratch_plan)));

        let path = std::env::temp_dir().join(format!(
            "helios-integrated-scratch-sizing-{}.bin",
            std::process::id()
        ));
        let blob: Vec<u8> = (0..2 * BLOCK).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&blob).unwrap();
            f.sync_all().unwrap();
        }
        let pinned = Arc::new(std::fs::File::open(&path).unwrap());

        let dst = crate::os::allocate_aligned(2 * BLOCK).unwrap();
        unsafe { std::ptr::write_bytes(dst as *mut u8, 0, 2 * BLOCK) };
        // Non-BLOCK-aligned file/destination pair forces the BouncePool scratch path.
        let chunks = vec![super::super::payload::test_mapped_host_chunk(
            pinned,
            137,
            dst as u64 + 19,
            BLOCK + 25,
        )];
        let gate = super::super::payload::RegistrationGate::new(vec![dst as u64 + 2 * BLOCK as u64]);
        let cancel = AtomicBool::new(false);
        let reader_active = AtomicBool::new(false);
        let exec_saw_reader_active = AtomicBool::new(false);
        let cache_saw_reader_active = AtomicBool::new(true);

        let (progress, observation) = StartupProgress::observed();
        let load_phase = progress.phase("Load weights", Some((BLOCK + 25) as u64));
        let mut state = ();

        let overlap_cache_sizing =
            can_overlap_cache_sizing(true, std::slice::from_ref(&scratch_plan));
        let pages = run_overlapped_host_startup(
            &mut state,
            false,
            overlap_cache_sizing,
            &cancel,
            || gate.close(),
            load_phase,
            (BLOCK + 25) as u64,
            &progress,
            |phase| {
                reader_active.store(true, Ordering::Release);
                let result = unsafe {
                    super::super::payload::load_mapped_host_chunks(
                        &chunks,
                        &path,
                        phase,
                        1,
                        1,
                        &cancel,
                        Some(&gate),
                        &[],
                        1,
                    )
                };
                // BouncePool has now dropped and released its scratch mapping.
                reader_active.store(false, Ordering::Release);
                result
            },
            |_| Ok(()),
            |_, stage_progress| {
                while !reader_active.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                exec_saw_reader_active.store(true, Ordering::Release);
                stage_progress.phase("Prepare kernels", None).finish("1 kernel");
                stage_progress
                    .phase("Prepare execution", None)
                    .finish("concurrency 1");
                // Unblock the host reader after execution prep so it drains before cache sizing.
                gate.advance();
                Ok(())
            },
            |_, stage_progress| {
                let active = reader_active.load(Ordering::Acquire);
                cache_saw_reader_active.store(active, Ordering::Release);
                stage_progress.phase("Plan cache", None).finish("planned");
                Ok(negotiated_pages(active))
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();

        unsafe { crate::os::free_aligned(dst, 2 * BLOCK) };
        let _ = std::fs::remove_file(&path);

        assert!(
            exec_saw_reader_active.load(Ordering::Acquire),
            "execution setup should still overlap with active host reader"
        );
        assert!(
            !cache_saw_reader_active.load(Ordering::Acquire),
            "integrated cache sizing must wait until scratch-using host reader has drained"
        );
        assert_eq!(
            pages, drained_pages,
            "integrated startup with scratch host reader must negotiate the same page count as drained"
        );

        let stages: Vec<StartupStage> = observation
            .completed_phases()
            .into_iter()
            .map(|snap| snap.stage)
            .collect();
        assert_eq!(
            stages,
            vec![
                StartupStage::LoadWeights,
                StartupStage::PrepareKernels,
                StartupStage::PrepareExecution,
                StartupStage::PlanCache,
            ]
        );
    }

    #[test]
    fn device_pool_tuning_outputs_are_excluded_from_payload_backed_and_tuning_spans() {
        use super::super::format::Allocation;
        use super::super::protobuf::wire;

        let mut core = Core {
            resources: std::collections::HashMap::new(),
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "weights".into(),
                    memory: Memory::Device,
                    nbytes: 4096,
                    alignment: 256,
                    file: None,
                    data_spans: Vec::new(),
                    sources: Vec::new(),
                    relocations: Vec::new(),
                    address: None,
                    sizing: None,
                },
                Allocation {
                    name: "pool_by_capacity".into(),
                    memory: Memory::Device,
                    nbytes: 16 << 20,
                    alignment: 256,
                    file: None,
                    data_spans: Vec::new(),
                    sources: Vec::new(),
                    relocations: Vec::new(),
                    address: None,
                    sizing: Some(wire::Sizing {
                        capacity: wire::Capacity::DevicePool as i32,
                        ..Default::default()
                    }),
                },
                Allocation {
                    name: "pool_by_channel".into(),
                    memory: Memory::Device,
                    nbytes: 8 << 20,
                    alignment: 256,
                    file: None,
                    data_spans: Vec::new(),
                    sources: Vec::new(),
                    relocations: Vec::new(),
                    address: None,
                    sizing: None,
                },
            ],
            modules: Vec::new(),
            functions: Vec::new(),
            graphs: Vec::new(),
            reservations: Vec::new(),
            context: Default::default(),
            execution: None,
            events: Vec::new(),
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
        };
        let exec = wire::Execution {
            async_transfers: vec![wire::AsyncTransfer {
                name: "moe_pool".into(),
                device_pool: "pool_by_channel".into(),
                ..Default::default()
            }],
            tuning_graphs: vec![wire::TuningGraph {
                name: "tiered_moe_init".into(),
                outputs: vec![
                    "pool_dir".into(),
                    "pool_dir_zero".into(),
                    "pool_dir_oob".into(),
                    "pool_cap_out".into(),
                    "pool_chan_out".into(),
                ],
                status_buffer: "tune_status".into(),
            }],
            buffers: vec![
                wire::Buffer {
                    name: "memory_capacity".into(),
                    nbytes: 16,
                    reference: Some(wire::Reference {
                        allocation: "capacity_alloc".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "scratch_buf".into(),
                    nbytes: 64,
                    reference: Some(wire::Reference {
                        allocation: "scratch_alloc".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "pool_dir".into(),
                    nbytes: 256,
                    reference: Some(wire::Reference {
                        allocation: "weights".into(),
                        offset: 64,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "pool_dir_zero".into(),
                    nbytes: 0,
                    reference: Some(wire::Reference {
                        allocation: "weights".into(),
                        offset: 320,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "pool_dir_oob".into(),
                    nbytes: 256,
                    reference: Some(wire::Reference {
                        allocation: "weights".into(),
                        offset: 4000,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "pool_cap_out".into(),
                    nbytes: 1024,
                    reference: Some(wire::Reference {
                        allocation: "pool_by_capacity".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "pool_chan_out".into(),
                    nbytes: 2048,
                    reference: Some(wire::Reference {
                        allocation: "pool_by_channel".into(),
                        offset: 512,
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        core.execution = Some(exec.clone());

        let pools = collect_device_pool_allocations(&core, Some(&exec));
        assert!(pools.contains("pool_by_capacity"));
        assert!(pools.contains("pool_by_channel"));
        assert!(!pools.contains("weights"));

        let mut allocations = std::collections::HashMap::new();
        allocations.insert(
            "capacity_alloc".into(),
            super::super::Storage {
                base: 0x08_0000,
                address: 0x08_0000,
                nbytes: 64,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "scratch_alloc".into(),
            super::super::Storage {
                base: 0x0c_0000,
                address: 0x0c_0000,
                nbytes: 256,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "weights".into(),
            super::super::Storage {
                base: 0x10_0000,
                address: 0x10_0000,
                nbytes: 4096,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "pool_by_capacity".into(),
            super::super::Storage {
                base: 0x20_0000,
                address: 0x20_0000,
                nbytes: 16 << 20,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "pool_by_channel".into(),
            super::super::Storage {
                base: 0x30_0000,
                address: 0x30_0000,
                nbytes: 8 << 20,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );

        let (payload_backed, tuning_spans) =
            collect_sleep_buffer_metadata(&exec, &allocations, &pools).unwrap();
        assert!(payload_backed.contains("capacity_alloc"));
        assert!(payload_backed.contains("weights"));
        assert!(!payload_backed.contains("scratch_alloc"));
        assert!(!payload_backed.contains("pool_by_capacity"));
        assert!(!payload_backed.contains("pool_by_channel"));
        assert_eq!(tuning_spans, vec![(0x10_0040, 256)]);
    }

    #[test]
    fn resolve_wake_tuning_graphs_gates_on_async_transfers_and_never_hard_fails_load() {
        use super::super::protobuf::wire;

        let mut allocations = std::collections::HashMap::new();
        allocations.insert(
            "dev_status".into(),
            super::super::Storage {
                base: 0x10_0000,
                address: 0x10_0000,
                nbytes: 64,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "host_status".into(),
            super::super::Storage {
                base: 0x20_0000,
                address: 0x20_0000,
                nbytes: 64,
                memory: Memory::MappedHost,
                fixed: false,
                mappings: Vec::new(),
            },
        );
        allocations.insert(
            "peer_status".into(),
            super::super::Storage {
                base: 0x30_0000,
                address: 0x30_0000,
                nbytes: 64,
                memory: Memory::Peer,
                fixed: false,
                mappings: Vec::new(),
            },
        );

        let names = vec!["init_dev".into(), "init_host".into()];
        let executables = vec![0x1001 as super::super::driver::Handle, 0x1002 as super::super::driver::Handle];

        let mut exec = wire::Execution {
            graphs: vec![wire::ExecutionGraph {
                name: "decode_b1".into(),
                tuned_bindings: vec![
                    wire::TunedBinding {
                        buffer: "dir0".into(),
                        tuning_graph: "init_dev".into(),
                    },
                    wire::TunedBinding {
                        buffer: "dir1".into(),
                        tuning_graph: "init_host".into(),
                    },
                ],
                ..Default::default()
            }],
            tuning_graphs: vec![
                wire::TuningGraph {
                    name: "init_dev".into(),
                    outputs: vec!["dir0".into()],
                    status_buffer: "st_dev".into(),
                },
                wire::TuningGraph {
                    name: "init_host".into(),
                    outputs: vec!["dir1".into()],
                    status_buffer: "st_host".into(),
                },
            ],
            buffers: vec![
                wire::Buffer {
                    name: "st_dev".into(),
                    nbytes: 4,
                    reference: Some(wire::Reference {
                        allocation: "dev_status".into(),
                        offset: 8,
                    }),
                    ..Default::default()
                },
                wire::Buffer {
                    name: "st_host".into(),
                    nbytes: 4,
                    reference: Some(wire::Reference {
                        allocation: "host_status".into(),
                        offset: 2,
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // Non-async cores return empty without inspecting tuning status buffers.
        assert!(resolve_wake_tuning_graphs(&exec, &names, &executables, &allocations).is_empty());

        // Async-transfer cores resolve both Device and unaligned MappedHost 4-byte status buffers
        // (including an exact-end boundary offset where offset + 4 == storage.nbytes).
        exec.async_transfers.push(wire::AsyncTransfer {
            name: "moe_pool".into(),
            device_pool: "pool".into(),
            ..Default::default()
        });
        exec.buffers[0].reference.as_mut().unwrap().offset = 60;
        let resolved = resolve_wake_tuning_graphs(&exec, &names, &executables, &allocations);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].name, "init_dev");
        assert_eq!(resolved[0].executable, executables[0]);
        assert_eq!(resolved[0].status_address, 0x10_003c);
        assert_eq!(resolved[1].name, "init_host");
        assert_eq!(resolved[1].executable, executables[1]);
        assert_eq!(resolved[1].status_address, 0x20_0002);

        // Any single unresolvable referenced tuner (wrong size, Peer memory, OOB offset, or
        // missing executable) returns empty all-or-nothing rather than partially replaying or
        // failing model load.
        let mut bad_size = exec.clone();
        bad_size.buffers[1].nbytes = 8;
        assert!(resolve_wake_tuning_graphs(&bad_size, &names, &executables, &allocations).is_empty());

        let mut peer_mem = exec.clone();
        peer_mem.buffers[1].reference.as_mut().unwrap().allocation = "peer_status".into();
        assert!(resolve_wake_tuning_graphs(&peer_mem, &names, &executables, &allocations).is_empty());

        let mut oob = exec.clone();
        oob.buffers[0].reference.as_mut().unwrap().offset = 62;
        assert!(resolve_wake_tuning_graphs(&oob, &names, &executables, &allocations).is_empty());

        assert!(resolve_wake_tuning_graphs(&exec, &names, &executables[..1], &allocations).is_empty());
    }

    #[test]
    fn grammar_delivery_topology_rejects_multi_rank_topologies() {
        let make_core = |gd: Option<protobuf::wire::GrammarDelivery>| Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(protobuf::wire::Execution {
                grammar_delivery: gd,
                ..Default::default()
            }),
            context: super::super::format::Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
        };
        let replicated_gd = protobuf::wire::GrammarDelivery {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 8,
            mask_words: 4,
            commit_token_capacity: 8,
            readiness_interval: None,
        };

        // Single-rank cores accept grammar_delivery.
        validate_grammar_delivery_topology(&[make_core(Some(replicated_gd.clone()))], None)
            .unwrap();

        // Multi-rank cores without grammar_delivery continue to succeed.
        validate_grammar_delivery_topology(&[make_core(None), make_core(None)], None).unwrap();

        // Single-host multi-GPU TP rejects grammar_delivery on rank 0 or peer ranks.
        assert!(validate_grammar_delivery_topology(
            &[make_core(Some(replicated_gd.clone())), make_core(None)],
            None,
        )
        .is_err());
        assert!(validate_grammar_delivery_topology(
            &[make_core(None), make_core(Some(replicated_gd.clone()))],
            None,
        )
        .is_err());

        // Multi-host cluster rejects grammar_delivery on every rank.
        let rank0 = ClusterRank {
            world: 2,
            rank: 0,
            export_id: "cluster-export".into(),
        };
        let rank1 = ClusterRank {
            world: 2,
            rank: 1,
            export_id: "cluster-export".into(),
        };
        validate_grammar_delivery_topology(&[make_core(None)], Some(&rank0)).unwrap();
        assert!(validate_grammar_delivery_topology(
            &[make_core(Some(replicated_gd.clone()))],
            Some(&rank0),
        )
        .is_err());
        assert!(
            validate_grammar_delivery_topology(&[make_core(Some(replicated_gd))], Some(&rank1))
                .is_err()
        );
    }

    #[test]
    fn unified_kv_priority_preserves_kv_for_memory_mode_and_stepdown_tokens() {
        use super::super::memory::MemorySnapshot;
        use super::super::policy::{EmbeddingProfile, UnifiedMemoryRequest, plan_unified_memory};

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        // Single KV page plane: 4 MiB/page, up to 32,768 pages (2M tokens at 64 tokens/page).
        let core = Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 1],
            allocations: vec![super::super::format::Allocation {
                name: "kv".into(),
                nbytes: 0,
                alignment: (2 * mib) as usize,
                file: None,
                data_spans: Vec::new(),
                sources: Vec::new(),
                relocations: Vec::new(),
                address: None,
                memory: super::super::format::Memory::Device,
                sizing: Some(protobuf::wire::Sizing {
                    capacity: 1,
                    unit_bytes: 4 * mib,
                    minimum: 0,
                    maximum: 32_768,
                    pin_in_device: false,
                }),
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: super::super::format::Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
        };
        let cores = [core];
        let integrated = [true];
        let page_tokens = 64u64;
        // 4 slots * 131,072 tokens = 8,192 pages = 32 GiB.
        let context_tokens = 131_072u64;
        let prepared_active = 4usize;

        let auto_bytes = unified_kv_priority_bytes(
            &cores,
            &integrated,
            KvCacheLimit::Auto,
            None,
            prepared_active,
            context_tokens,
            page_tokens,
            0,
        );
        let memory_bytes = unified_kv_priority_bytes(
            &cores,
            &integrated,
            KvCacheLimit::Memory,
            None,
            prepared_active,
            context_tokens,
            page_tokens,
            0,
        );
        assert_eq!(auto_bytes, 32 * gib);
        assert_eq!(memory_bytes, auto_bytes);

        // Feeding `plan_unified_memory` with 50 GiB available after fixed weights and 48 GiB
        // embedding tables keeps 32 GiB reserved for KV under `--kv-cache-limit memory` (18 GiB
        // surplus -> Disk with promotion budget, not Ram), matching `--kv-cache-limit auto`.
        let embedding = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: false,
            has_prefetch_mailboxes: false,
            weight_bytes: 48 * gib,
            scale_bytes: 0,
            smallest_table_weight_bytes: 4 * gib,
            staging_and_queue_bytes: 64 * mib,
        };
        let mem_plan = plan_unified_memory(UnifiedMemoryRequest {
            memory: MemorySnapshot {
                free: 50 * gib,
                total: 128 * gib,
            },
            memory_limit: Some(super::super::MemoryLimit::Reserve(0)),
            default_headroom: 0,
            fixed_model_bytes: 0,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: memory_bytes,
            embedding,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(mem_plan.surplus_above_kv, 18 * gib);
        assert_eq!(mem_plan.embedding.storage, crate::engram::Storage::Disk);
        assert!(
            mem_plan.embedding.cache_bytes >= 4 * gib
                && mem_plan.embedding.cache_bytes <= 18 * gib
        );

        // `Tokens(128)` (2 pages) fails at `prepared_active = 4` but succeeds at `active = 1`
        // when `max_concurrency` is omitted (automatic step-down) -> reserves exact 2-page cost.
        let stepdown_bytes = unified_kv_priority_bytes(
            &cores,
            &integrated,
            KvCacheLimit::Tokens(std::num::NonZeroU64::new(128).unwrap()),
            None,
            prepared_active,
            context_tokens,
            page_tokens,
            0,
        );
        assert_eq!(stepdown_bytes, 8 * mib);

        // Explicit `--max-concurrency 4` with `Tokens(128)` cannot step down -> reserves u64::MAX
        // so doomed runs do not eagerly promote embeddings to RAM.
        let explicit_doomed = unified_kv_priority_bytes(
            &cores,
            &integrated,
            KvCacheLimit::Tokens(std::num::NonZeroU64::new(128).unwrap()),
            Some(4),
            prepared_active,
            context_tokens,
            page_tokens,
            0,
        );
        assert_eq!(explicit_doomed, u64::MAX);

        // MTP core (`draft_page_offset = 2`) with `Tokens(128)` (2 pages < 3 minimum even at
        // active = 1) fails both checks -> reserves u64::MAX so `surplus_above_kv == 0` (Disk).
        let mtp_doomed = unified_kv_priority_bytes(
            &cores,
            &integrated,
            KvCacheLimit::Tokens(std::num::NonZeroU64::new(128).unwrap()),
            None,
            prepared_active,
            context_tokens,
            page_tokens,
            2,
        );
        assert_eq!(mtp_doomed, u64::MAX);
        let doomed_plan = plan_unified_memory(UnifiedMemoryRequest {
            memory: MemorySnapshot {
                free: 50 * gib,
                total: 128 * gib,
            },
            memory_limit: Some(super::super::MemoryLimit::Reserve(0)),
            default_headroom: 0,
            fixed_model_bytes: 0,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: mtp_doomed,
            embedding,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(doomed_plan.surplus_above_kv, 0);
        assert_eq!(doomed_plan.embedding.storage, crate::engram::Storage::Disk);

        // Zero-KV core (`page_tokens == 0`) reserves 0 KV bytes.
        assert_eq!(
            unified_kv_priority_bytes(
                &cores,
                &integrated,
                KvCacheLimit::Auto,
                None,
                prepared_active,
                context_tokens,
                0,
                0,
            ),
            0
        );
    }

    #[test]
    fn engram_startup_summary_formats_promotion_states_and_thresholds() {
        use crate::engram::{EngramPromotionSummary, Storage};

        // Pure RAM storage omits cache and promotion hints.
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Ram,
                resident_scales: false,
                promotion: EngramPromotionSummary {
                    resident_tables: 2,
                    total_tables: 2,
                    next_promotion_bytes: None,
                    all_tables_ram_bytes: 47 << 30,
                },
                resident_bytes: 47 << 30,
                cache_bytes: 0,
                prefetch_active: false,
            }),
            "47.0 GiB · RAM"
        );

        // Disk storage with 0 tables promoted keeps the established label and appends the next
        // promotion threshold rounded up so copying the value reaches promotion.
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Disk,
                resident_scales: true,
                promotion: EngramPromotionSummary {
                    resident_tables: 0,
                    total_tables: 2,
                    next_promotion_bytes: Some((22 << 30) + (920 << 20)),
                    all_tables_ram_bytes: 46 << 30,
                },
                resident_bytes: 1500 << 20,
                cache_bytes: 8192 << 20,
                prefetch_active: true,
            }),
            "1.5 GiB · disk weights, RAM scales · 8192 MiB row cache · lookahead prefetch · next RAM table at 22.90 GiB"
        );
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Disk,
                resident_scales: false,
                promotion: EngramPromotionSummary {
                    resident_tables: 0,
                    total_tables: 2,
                    next_promotion_bytes: Some((23 << 30) + 1),
                    all_tables_ram_bytes: 47 << 30,
                },
                resident_bytes: 0,
                cache_bytes: 0,
                prefetch_active: false,
            }),
            "disk · next RAM table at 23.01 GiB"
        );

        // Partial promotion reports promoted count and next threshold.
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Disk,
                resident_scales: true,
                promotion: EngramPromotionSummary {
                    resident_tables: 1,
                    total_tables: 2,
                    next_promotion_bytes: Some(46 << 30),
                    all_tables_ram_bytes: 46 << 30,
                },
                resident_bytes: 24 << 30,
                cache_bytes: 114 << 20,
                prefetch_active: true,
            }),
            "24.0 GiB · disk (1/2 tables RAM, disk+RAM scales) · 114 MiB row cache · lookahead prefetch · next RAM table at 46.00 GiB"
        );
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Disk,
                resident_scales: false,
                promotion: EngramPromotionSummary {
                    resident_tables: 1,
                    total_tables: 2,
                    next_promotion_bytes: Some(47 << 30),
                    all_tables_ram_bytes: 47 << 30,
                },
                resident_bytes: 23 << 30,
                cache_bytes: 0,
                prefetch_active: false,
            }),
            "23.0 GiB · disk (1/2 tables RAM) · next RAM table at 47.00 GiB"
        );

        // All tables promoted under disk omits row cache, prefetch, and threshold hint.
        assert_eq!(
            format_engram_startup_summary(&EngramStartupSummary {
                storage: Storage::Disk,
                resident_scales: true,
                promotion: EngramPromotionSummary {
                    resident_tables: 2,
                    total_tables: 2,
                    next_promotion_bytes: None,
                    all_tables_ram_bytes: 46 << 30,
                },
                resident_bytes: 47 << 30,
                cache_bytes: 0,
                prefetch_active: false,
            }),
            "47.0 GiB · disk (all tables RAM)"
        );
    }
}
