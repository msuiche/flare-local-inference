/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Capability-based deployment selection for multi-deployment payload cores.
//!
//! When a payload core contains multiple deployments for one `(architecture, tensor_parallel)`
//! topology, selection evaluates every authenticated deployment purely from its structural
//! capabilities (`Capacity::DEVICE_POOL`, `Execution.async_transfers`, `ExternalExtentTable`,
//! concurrency, and speculative widths) and pre-context memory feasibility against the target
//! devices and [`LoadOptions`]. No deployment variant names or policy labels exist in metadata
//! or selection logic.
//!
//! At the same concurrency and shared-cache fit, selection prefers resident deployments:
//! pure-VRAM fixed residency first, then fixed residency backed by
//! mapped-host weights, then pooled deployments without external disk extents (if present), and
//! finally pooled asynchronous-transfer deployments (which then fill pinned host RAM before
//! spilling cold extents to disk as a last resort).

use std::collections::HashMap;
use std::num::NonZeroU64;

use flare_selene::{CacheGeometry, Plane, geometry::CodecField};

use crate::{
    Result,
    core::schema::{self, wire as pwire},
};

use super::{
    DeviceCapability, KvCacheExtend, KvCacheLimit, LoadOptions, MemoryLimit,
    cache_memory::alias_plane,
    format::invalid,
    memory::{
        EngramHostPlan, HEADROOM_BYTES, KvPlaneBounds, MemorySnapshot, MinCacheRequirement,
        PrefixCachePlan, ReplicationAllocation, ReplicationRegion,
        async_transfer_device_reserve_from_specs, integrated_offload_host_budget, limited_budget,
        max_sequence_pages, min_cache_requirement,
        plan_prefix_cache_overhead, pre_context_overhead_bytes, replicated_kv_planes,
        size_device_pool_step,
    },
    protobuf::wire as rwire,
};

/// Static host-memory geometry of a deployment's Engram embedding tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngramMemoryProfile {
    pub has_tables: bool,
    pub has_scale_planes: bool,
    /// Resident weight-plane bytes shared once per host across all local ranks (unpartitioned tables).
    pub shared_weight_bytes: u64,
    /// Resident scale-plane bytes shared once per host across all local ranks (unpartitioned tables).
    pub shared_scale_bytes: u64,
    /// Pinned host staging bytes shared once per host when all tables are unpartitioned.
    pub shared_staging_bytes: u64,
    /// Prefetch queue bytes shared once per host when all tables are unpartitioned.
    pub shared_prefetch_queue_bytes: u64,
}

/// Per-rank host-memory bytes owned by one rank's delivery group when Engram tables are
/// partitioned across ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramRankBytes {
    pub weight_bytes: u64,
    pub scale_bytes: u64,
    pub staging_bytes: u64,
    pub prefetch_queue_bytes: u64,
}

/// Per-rank static and runtime-sized memory profile extracted from one authenticated `RankBody`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankMemoryProfile {
    pub rank: u32,
    pub fixed_device_bytes: u64,
    pub fixed_mapped_host_bytes: u64,
    /// True when this rank's allocations, module globals, or kernels reference CUDA TMA (`CUtensorMap`).
    pub uses_tma: bool,
    pub device_pools: Vec<DevicePoolBounds>,
    /// Per-allocation bounds for every `Capacity::KV_PAGES` plane, sorted by allocation name.
    pub kv_planes: Vec<KvPlaneBounds>,
    pub state_row_name: String,
    pub state_row_unit_bytes: u64,
    pub state_row_alignment: u64,
    pub state_row_maximum: u64,
    /// Resolved checkpoint codec fields mapped onto this rank's runtime-sized allocations.
    pub codec_fields: Vec<CodecField>,
    /// `(alignment, max_host_pool_bytes)` for every declared `Execution.async_transfers` channel.
    pub async_channels: Vec<(u32, u64)>,
    pub has_external_extents: bool,
    /// Per-rank Engram host-memory bytes owned when tables are partitioned across ranks.
    pub engram: EngramRankBytes,
}

/// Bounds of one runtime-sized `Capacity::DEVICE_POOL` allocation on one rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePoolBounds {
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub alignment: u64,
}

/// Structural capabilities and memory requirements of one authenticated deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeploymentCapabilities {
    pub index: usize,
    pub deployment_id: String,
    pub hardware_identity: String,
    pub architecture: [i32; 2],
    pub tensor_parallel: u32,
    pub cluster_world: Option<u32>,
    pub has_device_pool: bool,
    pub has_async_transfers: bool,
    pub has_external_extents: bool,
    pub has_mapped_host_weights: bool,
    pub max_active: u64,
    pub speculative_widths: Vec<u64>,
    pub max_draft_tokens: u64,
    pub has_decode_graph: bool,
    pub spec_state_rows_per_request: u64,
    pub plain_state_rows_per_request: u64,
    pub spec_draft_page_offset: u64,
    pub plain_draft_page_offset: u64,
    pub max_sequence_tokens: u64,
    pub page_tokens: u64,
    /// Scheduler tokens per page, including all shards of a sequence-parallel KV page.
    pub logical_page_tokens: u64,
    pub reserve_bytes: u64,
    pub engram: EngramMemoryProfile,
    pub input_window_bytes: u64,
    pub source_window_bytes: u64,
    pub has_codec_layout: bool,
    pub has_gpu_codec_module: bool,
    pub ranks: Vec<RankMemoryProfile>,
}

/// Selection inputs supplied by a caller before CUDA contexts are created.
#[derive(Clone, Debug, Default)]
pub struct CapabilitySelection {
    /// Pre-context capabilities of the target local CUDA devices (one per local rank).
    pub devices: Vec<DeviceCapability>,
    /// Available and total host RAM for discrete mapped-host and async-transfer sizing.
    /// When `None`, Helios queries the local host budget when needed.
    pub host_ram: Option<MemorySnapshot>,
    /// Effective serving load options (memory limits, pool limits, concurrency, speculation).
    pub options: LoadOptions,
}

/// Pre-context capabilities observed on one host serving a single rank of a multi-host deployment.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RankCapability {
    /// Observed GPU capability for this rank's local device, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<DeviceCapability>,
    /// Raw host RAM snapshot on this rank's host, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram: Option<MemorySnapshot>,
}

/// Outcome of capability-based deployment selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedDeployment {
    pub index: usize,
    pub deployment_id: String,
    /// Short human-readable summary of why this deployment was selected among multiple candidates.
    pub summary: String,
}

impl DeploymentCapabilities {
    /// Extract structural capabilities from an authenticated `DeploymentBody` and its `RankBody`s.
    pub fn from_bodies(
        index: usize,
        hardware_identity: &str,
        deployment: &pwire::DeploymentBody,
        ranks: &[pwire::RankBody],
    ) -> Result<Self> {
        if deployment.architecture.len() != 2 {
            return Err(invalid("deployment architecture must specify [major, minor]"));
        }
        let architecture = [deployment.architecture[0], deployment.architecture[1]];
        let contract = deployment.contract.as_ref();
        let model_contract = contract.and_then(|c| c.model_contract.as_ref());
        let diffusion_only =
            model_contract.is_some_and(crate::core::schema::is_diffusion_only_contract);
        let raw_page_tokens = contract.map_or(0, |c| c.page_tokens);
        let page_tokens = if diffusion_only && raw_page_tokens == 0 {
            0
        } else {
            raw_page_tokens.max(1)
        };
        let max_sequence_tokens = contract.map_or(0, |c| c.max_sequence_tokens);
        let reserve_bytes = contract.and_then(|c| c.reserve_bytes).unwrap_or(0);
        let speculative_widths = contract
            .map(|c| c.speculative_widths.clone())
            .unwrap_or_default();
        let execution_graphs = ranks
            .first()
            .and_then(|r| r.execution.as_ref())
            .map(|e| e.graphs.as_slice())
            .unwrap_or(&[]);
        let has_decode_graph = execution_graphs.is_empty()
            || execution_graphs.iter().any(|g| g.kind == "decode");
        let max_draft_tokens = if execution_graphs.is_empty() {
            speculative_widths
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .saturating_sub(1)
        } else {
            execution_graphs
                .iter()
                .filter(|g| g.kind == "speculative" && g.draft_source == 1)
                .filter_map(|g| g.draft_tokens)
                .max()
                .unwrap_or(0) as u64
        };
        let logical_page_tokens = if diffusion_only && raw_page_tokens == 0 {
            model_contract
                .and_then(|model| model.cache.as_ref())
                .map_or(0, |cache| cache.page_tokens)
        } else {
            model_contract
                .and_then(|model| model.cache.as_ref())
                .map(|cache| cache.page_tokens)
                .filter(|&tokens| tokens != 0)
                .unwrap_or(page_tokens)
        };
        let model_graphs = model_contract
            .map(|m| m.graphs.as_slice())
            .unwrap_or(&[]);
        let graph_in_execution = |graph: &rwire::GraphContract| -> Option<Option<&rwire::ExecutionGraph>> {
            if execution_graphs.is_empty() {
                Some(None)
            } else {
                execution_graphs
                    .iter()
                    .find(|eg| eg.name == graph.graph)
                    .map(Some)
            }
        };
        let is_spec_graph = |graph: &rwire::GraphContract, exec: Option<&rwire::ExecutionGraph>| {
            match exec {
                Some(eg) => {
                    let is_diffusion = crate::execution::GraphKind::try_from(eg.kind.as_str())
                        .is_ok_and(crate::execution::GraphKind::is_diffusion);
                    eg.kind != "decode"
                        && (is_diffusion || eg.speculation_enabled != Some(false))
                        && eg.draft_source != 2
                }
                None => graph.kind != rwire::GraphOperation::Decode as i32,
            }
        };
        let is_plain_graph = |graph: &rwire::GraphContract, exec: Option<&rwire::ExecutionGraph>| {
            match exec {
                Some(eg) => eg.kind != "speculative" && eg.speculation_enabled != Some(true),
                None => graph.kind != rwire::GraphOperation::Speculative as i32,
            }
        };
        let spec_state_rows_per_request = model_graphs
            .iter()
            .filter_map(|g| {
                let exec = graph_in_execution(g)?;
                is_spec_graph(g, exec).then_some(g.state_rows_per_request)
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let plain_state_rows_per_request = model_graphs
            .iter()
            .filter_map(|g| {
                let exec = graph_in_execution(g)?;
                is_plain_graph(g, exec).then_some(g.state_rows_per_request)
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let page_tables = model_contract
            .and_then(|m| m.cache.as_ref())
            .map(|c| c.page_tables.as_slice())
            .unwrap_or(&[]);
        let max_draft_page_offset =
            |pred: &dyn Fn(&rwire::GraphContract, Option<&rwire::ExecutionGraph>) -> bool| -> u64 {
                page_tables
                    .iter()
                    .filter(|view| {
                        model_graphs.iter().any(|g| {
                            let Some(exec) = graph_in_execution(g) else {
                                return false;
                            };
                            pred(g, exec) && g.inputs.iter().any(|b| b.buffer == view.buffer)
                        })
                    })
                    .map(|view| view.page_offset)
                    .max()
                    .unwrap_or(0)
            };
        let spec_draft_page_offset = max_draft_page_offset(&is_spec_graph);
        let plain_draft_page_offset = max_draft_page_offset(&is_plain_graph);
        let mut max_active = contract.and_then(|c| c.max_active).unwrap_or(0);
        if max_active == 0 {
            max_active = ranks
                .first()
                .and_then(|r| r.execution.as_ref())
                .map_or(1, |e| e.max_active)
                .max(1);
        }

        let codec_layout = model_contract
            .and_then(|m| m.cache.as_ref())
            .and_then(|c| c.codec_layout.as_ref());
        let has_codec_layout = codec_layout.is_some();
        let has_gpu_codec_module = codec_layout
            .and_then(|l| l.gpu_module.as_deref())
            .filter(|name| !name.is_empty())
            .is_some_and(|name| {
                !ranks.is_empty()
                    && ranks
                        .iter()
                        .all(|rank| rank.modules.iter().any(|module| module.name == name))
            });

        let rank0_buffers = ranks
            .first()
            .and_then(|r| r.execution.as_ref())
            .map(|e| e.buffers.as_slice())
            .unwrap_or(&[]);
        let mut max_input_bytes = 0u64;
        for graph in model_graphs {
            let mut graph_bytes = 0u64;
            for binding in graph
                .inputs
                .iter()
                .filter(|b| b.source == rwire::ValueSource::ImageTensor as i32)
            {
                if let Some(buf) = rank0_buffers.iter().find(|buf| buf.name == binding.buffer) {
                    graph_bytes = graph_bytes
                        .checked_add(buf.nbytes)
                        .ok_or_else(|| invalid("prepared image input extent overflows"))?;
                }
            }
            max_input_bytes = max_input_bytes.max(graph_bytes);
        }
        let input_window_bytes = if max_input_bytes == 0 {
            0
        } else {
            max_input_bytes
                .checked_add(4096)
                .ok_or_else(|| invalid("prepared input staging extent overflows"))?
        };
        #[cfg(feature = "images")]
        let source_window_bytes = if input_window_bytes == 0 {
            0
        } else if let Some(vision_proto) = model_contract
            .and_then(|m| m.vision.as_ref())
            .filter(|v| v.max_images > 0)
        {
            let vision = crate::model::VisionCapabilities {
                feature_slots: usize::try_from(if vision_proto.feature_slots == 0 {
                    max_active
                } else {
                    vision_proto.feature_slots
                })
                .map_err(|_| invalid("prepared vision feature slots exceed usize"))?,
                features_per_request: usize::try_from(vision_proto.features_per_request)
                    .map_err(|_| invalid("prepared vision features_per_request exceeds usize"))?,
                max_images: usize::try_from(vision_proto.max_images)
                    .map_err(|_| invalid("prepared vision max_images exceeds usize"))?,
                patches_per_feature: usize::try_from(vision_proto.patches_per_feature)
                    .map_err(|_| invalid("prepared vision patches_per_feature exceeds usize"))?,
                patch_capacities: vision_proto
                    .patch_capacities
                    .iter()
                    .map(|&n| {
                        usize::try_from(n)
                            .map_err(|_| invalid("prepared vision patch capacity exceeds usize"))
                    })
                    .collect::<Result<Vec<_>>>()?,
                patch_features: usize::try_from(vision_proto.patch_features)
                    .map_err(|_| invalid("prepared vision patch_features exceeds usize"))?,
            };
            let context_tokens = usize::try_from(max_sequence_tokens)
                .map_err(|_| invalid("prepared context ceiling exceeds usize"))?;
            crate::frontend::images::ImageLimits::for_vision(&vision, context_tokens)?
                .source_retention_bytes()?
        } else {
            crate::frontend::images::ImageLimits::default().source_retention_bytes()?
        };
        #[cfg(not(feature = "images"))]
        let source_window_bytes = 0u64;

        let replication_ranks: Vec<_> = ranks
            .iter()
            .map(|rank| {
                let allocations = rank
                    .allocations
                    .iter()
                    .map(|alloc| ReplicationAllocation {
                        name: &alloc.name,
                        device: alloc.memory == rwire::Memory::Device as i32,
                        alignment: alloc.alignment,
                        sizing: alloc.sizing.as_ref(),
                    })
                    .collect();
                (allocations, rank.execution.as_ref())
            })
            .collect();
        let replication_regions: Vec<_> = model_contract
            .and_then(|m| m.cache.as_ref())
            .map_or(&[][..], |cache| cache.regions.as_slice())
            .iter()
            .filter_map(|region| {
                let storage = region.storage.as_ref()?;
                Some(ReplicationRegion {
                    buffer: &storage.buffer,
                    offset: storage.offset,
                    stride: storage.stride,
                    nbytes: storage.nbytes,
                    paged_replicated: region.replicated
                        && matches!(
                            rwire::HistoryKind::try_from(region.kind),
                            Ok(rwire::HistoryKind::PagedKeyValue | rwire::HistoryKind::PagedLatent)
                        ),
                })
            })
            .collect();
        let replicated_planes = replicated_kv_planes(&replication_ranks, &replication_regions);

        let mut has_device_pool = false;
        let mut has_async_transfers = false;
        let mut has_external_extents = false;
        let mut has_mapped_host_weights = false;
        let mut rank_profiles = Vec::with_capacity(ranks.len());

        for rank in ranks {
            let mut fixed_device_bytes = 0u64;
            let mut fixed_mapped_host_bytes = 0u64;
            let mut mapped_host_allocations = std::collections::HashSet::new();
            let mut named_device_pools = Vec::new();
            let mut kv_planes = Vec::new();
            let mut seen_state_rows = false;
            let mut state_row_name = String::new();
            let mut state_row_unit_bytes = 0u64;
            let mut state_row_alignment = 1u64;
            let mut state_row_maximum = 0u64;

            for alloc in &rank.allocations {
                if let Some(sizing) = &alloc.sizing {
                    match rwire::Capacity::try_from(sizing.capacity) {
                        Ok(rwire::Capacity::DevicePool) => {
                            has_device_pool = true;
                            let (min_bytes, max_bytes) = schema::sizing_bounds_bytes(
                                sizing.unit_bytes,
                                sizing.minimum,
                                sizing.maximum,
                                alloc.alignment,
                            )
                            .ok_or_else(|| invalid("device pool sizing bounds overflow"))?;
                            named_device_pools.push((
                                alloc.name.as_str(),
                                DevicePoolBounds {
                                    min_bytes,
                                    max_bytes,
                                    alignment: alloc.alignment,
                                },
                            ));
                        }
                        Ok(rwire::Capacity::KvPages) => {
                            kv_planes.push(KvPlaneBounds {
                                name: alloc.name.clone(),
                                unit_bytes: sizing.unit_bytes,
                                alignment: alloc.alignment.max(1),
                                maximum: sizing.maximum,
                                pin_in_device: sizing.pin_in_device,
                                replicated: replicated_planes.contains(&alloc.name),
                            });
                        }
                        Ok(rwire::Capacity::StateRows) => {
                            if seen_state_rows {
                                return Err(invalid(
                                    "rank declares more than one continuation-row allocation",
                                ));
                            }
                            seen_state_rows = true;
                            state_row_name = alloc.name.clone();
                            state_row_unit_bytes = sizing.unit_bytes;
                            state_row_alignment = alloc.alignment.max(1);
                            state_row_maximum = sizing.maximum;
                        }
                        Err(_) => {}
                    }
                } else {
                    match rwire::Memory::try_from(alloc.memory) {
                        Ok(rwire::Memory::Device) => {
                            fixed_device_bytes = fixed_device_bytes
                                .checked_add(alloc.nbytes)
                                .ok_or_else(|| invalid("fixed device memory overflow"))?;
                        }
                        Ok(rwire::Memory::MappedHost) => {
                            fixed_mapped_host_bytes = fixed_mapped_host_bytes
                                .checked_add(alloc.nbytes)
                                .ok_or_else(|| invalid("fixed mapped host memory overflow"))?;
                            mapped_host_allocations.insert(alloc.name.as_str());
                        }
                        Ok(rwire::Memory::Peer) | Err(_) => {}
                    }
                }
            }
            named_device_pools.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let device_pools: Vec<DevicePoolBounds> =
                named_device_pools.into_iter().map(|(_, bounds)| bounds).collect();
            kv_planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));

            let uses_tma = rank.allocations.iter().any(|alloc| {
                alloc
                    .relocations
                    .iter()
                    .any(|rel| rel.kind == rwire::RelocationKind::TensorMap as i32)
            }) || rank.modules.iter().any(|module| {
                module.globals.iter().any(|global| {
                    global
                        .relocations
                        .iter()
                        .any(|rel| rel.kind == rwire::RelocationKind::TensorMap as i32)
                })
            }) || rank.functions.iter().any(|function| {
                function.parameter_sizes.iter().any(|&size| size >= 128)
            });

            if !mapped_host_allocations.is_empty()
                && (rank.initializers.iter().any(|init| {
                    mapped_host_allocations.contains(init.allocation.as_str())
                        && is_weight_payload(init.source.as_ref())
                }) || rank.strided_initializers.iter().any(|strided| {
                    is_weight_payload(strided.source.as_ref())
                        && strided
                            .fields
                            .iter()
                            .any(|field| mapped_host_allocations.contains(field.allocation.as_str()))
                }))
            {
                has_mapped_host_weights = true;
            }

            let codec_fields = codec_layout
                .and_then(|layout| rank_codec_fields(rank, layout))
                .unwrap_or_default();

            let async_channels: Vec<(u32, u64)> = rank
                .execution
                .as_ref()
                .map(|exec| {
                    exec.async_transfers
                        .iter()
                        .map(|c| (c.alignment, c.max_host_pool_bytes))
                        .collect()
                })
                .unwrap_or_default();
            if !async_channels.is_empty() {
                has_async_transfers = true;
            }
            let rank_has_extents = !rank.external_extents.is_empty()
                || rank.execution.as_ref().is_some_and(|exec| {
                    exec.async_transfers
                        .iter()
                        .any(|channel| !channel.extents.is_empty())
                });
            if rank_has_extents {
                has_external_extents = true;
            }

            rank_profiles.push(RankMemoryProfile {
                rank: rank.rank,
                fixed_device_bytes,
                fixed_mapped_host_bytes,
                uses_tma,
                device_pools,
                kv_planes,
                state_row_name,
                state_row_unit_bytes,
                state_row_alignment,
                state_row_maximum,
                codec_fields,
                async_channels,
                has_external_extents: rank_has_extents,
                engram: EngramRankBytes::default(),
            });
        }

        let engram = extract_engram_profile(deployment.engram.as_ref(), ranks, &mut rank_profiles)?;

        let tensor_parallel = if deployment.tensor_parallel == 0 {
            ranks.len() as u32
        } else {
            deployment.tensor_parallel
        };

        Ok(Self {
            index,
            deployment_id: deployment.deployment_id.clone(),
            hardware_identity: hardware_identity.to_owned(),
            architecture,
            tensor_parallel,
            cluster_world: deployment.cluster.as_ref().map(|c| c.world),
            has_device_pool,
            has_async_transfers,
            has_external_extents,
            has_mapped_host_weights,
            max_active,
            speculative_widths,
            max_draft_tokens,
            has_decode_graph,
            spec_state_rows_per_request,
            plain_state_rows_per_request,
            spec_draft_page_offset,
            plain_draft_page_offset,
            max_sequence_tokens,
            page_tokens,
            logical_page_tokens,
            reserve_bytes,
            engram,
            input_window_bytes,
            source_window_bytes,
            has_codec_layout,
            has_gpu_codec_module,
            ranks: rank_profiles,
        })
    }

    /// Structural preference rank: pure-VRAM residency first, then resident deployments backed by
    /// mapped-host weights, then non-disk pooled, then disk-capable pooled offload, broken
    /// deterministically by `deployment_id`.
    pub fn structural_rank(&self) -> (bool, bool, bool, bool, &str) {
        (
            self.has_external_extents,
            self.has_async_transfers,
            self.has_device_pool,
            self.has_mapped_host_weights,
            self.deployment_id.as_str(),
        )
    }

    /// Concise structural capability label for operator logs and diagnostics.
    pub fn mode_label(&self) -> &'static str {
        match (
            self.has_device_pool,
            self.has_async_transfers,
            self.has_external_extents,
            self.has_mapped_host_weights,
        ) {
            (false, false, false, false) => "resident",
            (false, false, false, true) => "resident + mapped host",
            (true, true, true, _) => "pooled + async offload",
            (true, true, false, _) => "pooled + async",
            (true, false, _, _) => "pooled",
            (false, true, _, _) => "async",
            (false, false, true, _) => "external extents",
        }
    }

    /// Return `Ok(())` when this deployment satisfies the requested serving capabilities in
    /// `options`, or a diagnostic explanation naming this deployment when it does not.
    pub fn check_requested_capabilities(
        &self,
        options: &LoadOptions,
    ) -> std::result::Result<(), String> {
        if let Some(req_active) = options.max_concurrency
            && self.max_active < req_active as u64
        {
            return Err(format!(
                "{}: max_active {} < requested {}",
                self.deployment_id, self.max_active, req_active
            ));
        }
        if let Some(req_draft) = options.mtp_draft_tokens {
            if req_draft == 0 && !self.has_decode_graph {
                return Err(format!(
                    "{}: does not include non-speculative decode graphs (re-export with --include-no-mtp)",
                    self.deployment_id
                ));
            }
            if req_draft > 0 && req_draft as u64 > self.max_draft_tokens {
                return Err(format!(
                    "{}: supports at most {} speculative draft tokens, requested {}",
                    self.deployment_id, self.max_draft_tokens, req_draft
                ));
            }
        }
        if options.pool_vram_limit.is_some() && !self.has_device_pool {
            return Err(format!(
                "{}: no runtime-sized DEVICE_POOL for --pool-vram",
                self.deployment_id
            ));
        }
        if options.pool_ram_limit.is_some() && !self.has_async_transfers {
            return Err(format!(
                "{}: no async transfer channel for --pool-ram",
                self.deployment_id
            ));
        }
        if options
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && !self.engram.has_tables
        {
            return Err(format!(
                "{}: no embedding table catalog for --embedding-table-cache-size",
                self.deployment_id
            ));
        }
        if options.embedding_table_resident_scales == Some(true) {
            if !self.engram.has_tables {
                return Err(format!(
                    "{}: no embedding table catalog for --embedding-table-resident-scales",
                    self.deployment_id
                ));
            }
            if !self.engram.has_scale_planes {
                return Err(format!(
                    "{}: embedding tables have no scale plane for --embedding-table-resident-scales",
                    self.deployment_id
                ));
            }
        }
        if self.page_tokens == 0 {
            if options.prefix_cache.enabled()
                || options.prefix_cache.compression != crate::offload::KvCompression::Off
            {
                return Err(format!(
                    "{}: does not support prefix-cache offload without a KV cache",
                    self.deployment_id
                ));
            }
            if options.kv_cache_limit != super::KvCacheLimit::Auto {
                return Err(format!(
                    "{}: does not support --kv-cache-limit without a KV cache",
                    self.deployment_id
                ));
            }
        }
        if options.prefix_cache.compression != crate::offload::KvCompression::Off {
            options
                .prefix_cache
                .validate_compression()
                .map_err(|err| format!("{}: {err}", self.deployment_id))?;
            options
                .prefix_cache
                .validate_topology(self.cluster_world.is_some() || options.cluster_rank.is_some())
                .map_err(|err| format!("{}: {err}", self.deployment_id))?;
            if !self.has_codec_layout {
                return Err(format!(
                    "{}: exported without a checkpoint codec layout for --lossless-kv-compression",
                    self.deployment_id
                ));
            }
            if options.prefix_cache.compression == crate::offload::KvCompression::Gpu
                && !self.has_gpu_codec_module
            {
                return Err(format!(
                    "{}: exported without embedded GPU codec kernels for --lossless-kv-compression gpu",
                    self.deployment_id
                ));
            }
        }
        Ok(())
    }

    /// Default serving headroom reserved beyond fixed allocations, minimum pools, and minimum
    /// caches when no explicit `--memory-limit` overrides it. Matches `memory.rs::headroom`.
    pub fn serving_headroom_bytes(&self) -> u64 {
        self.reserve_bytes.saturating_add(HEADROOM_BYTES)
    }

    /// Minimum aligned `Capacity::DEVICE_POOL` bytes required on `rank`.
    pub fn min_device_pool_bytes(rank: &RankMemoryProfile) -> Result<u64> {
        rank.device_pools.iter().try_fold(0u64, |acc, pool| {
            acc.checked_add(pool.min_bytes)
                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
        })
    }

    /// Host memory required on one host for this deployment's Engram embedding tables under
    /// `options`.
    pub fn engram_host_bytes(
        &self,
        requested_rank: Option<u32>,
        integrated: bool,
        options: &LoadOptions,
    ) -> Result<u64> {
        let selected_ranks = match self.selected_ranks_for_host(requested_rank) {
            Ok(ranks) => ranks,
            Err(reason) => return Err(invalid(reason)),
        };
        Ok(self
            .plan_engram_for_ranks(&selected_ranks, integrated, options)?
            .total_bytes)
    }

    fn selected_ranks_for_host(
        &self,
        requested_rank: Option<u32>,
    ) -> std::result::Result<Vec<&RankMemoryProfile>, String> {
        match requested_rank {
            Some(rank_id) => {
                let Some(rank) = self.ranks.iter().find(|r| r.rank == rank_id) else {
                    return Err(format!("rank {rank_id} is not present in deployment"));
                };
                Ok(vec![rank])
            }
            // Rank zero of a multi-host deployment runs only rank 0 locally on host 0; cluster-wide
            // feasibility across remote hosts uses `select_cluster_deployment`.
            None if self.cluster_world.is_some() => {
                let Some(rank) = self.ranks.iter().find(|r| r.rank == 0) else {
                    return Err("rank 0 is not present in deployment".into());
                };
                Ok(vec![rank])
            }
            None => Ok(self.ranks.iter().collect()),
        }
    }

    fn plan_engram_for_ranks(
        &self,
        selected_ranks: &[&RankMemoryProfile],
        integrated: bool,
        options: &LoadOptions,
    ) -> Result<EngramHostPlan> {
        let weight_bytes = selected_ranks.iter().try_fold(
            self.engram.shared_weight_bytes,
            |acc, rank| {
                acc.checked_add(rank.engram.weight_bytes)
                    .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
            },
        )?;
        let scale_bytes = selected_ranks.iter().try_fold(
            self.engram.shared_scale_bytes,
            |acc, rank| {
                acc.checked_add(rank.engram.scale_bytes)
                    .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
            },
        )?;
        let staging_bytes = selected_ranks.iter().try_fold(
            self.engram.shared_staging_bytes,
            |acc, rank| {
                acc.checked_add(rank.engram.staging_bytes)
                    .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))
            },
        )?;
        let prefetch_queue_bytes = selected_ranks.iter().try_fold(
            self.engram.shared_prefetch_queue_bytes,
            |acc, rank| {
                acc.checked_add(rank.engram.prefetch_queue_bytes)
                    .ok_or_else(|| invalid("embedding prefetch queue exceeds the memory budget"))
            },
        )?;
        // When `--embedding-table-storage` is `auto` (`None`), feasibility checks only mandatory
        // staging overhead because automatic tiering gracefully degrades down to uncached disk
        // when host or unified memory is tight.
        let auto_budget = options.embedding_table_storage.is_none().then_some(0);
        super::memory::plan_engram_host_memory_with_budget(
            self.engram.has_tables,
            self.engram.has_scale_planes,
            weight_bytes,
            scale_bytes,
            0,
            staging_bytes,
            prefetch_queue_bytes,
            integrated,
            auto_budget,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_prefix_cache_for_ranks(
        &self,
        selected_ranks: &[&RankMemoryProfile],
        active: u64,
        execution_rows: u64,
        minimum_pages: u64,
        integrated: bool,
        options: &LoadOptions,
        initial_host_budget: impl FnOnce(u64) -> Result<u64>,
    ) -> Result<PrefixCachePlan> {
        let cfg = &options.prefix_cache;
        let shard = self
            .cluster_world
            .map(|world| (selected_ranks[0].rank as usize, world as usize));
        let max_seq_pages = if self.logical_page_tokens == 0 {
            None
        } else {
            NonZeroU64::new(self.max_sequence_tokens)
                .map(|context| max_sequence_pages(context, self.logical_page_tokens as usize))
                .transpose()?
        };
        if !cfg.enabled() {
            return plan_prefix_cache_overhead(
                cfg,
                &[],
                selected_ranks.len(),
                active as usize,
                self.input_window_bytes,
                self.source_window_bytes,
                shard,
                integrated,
                max_seq_pages,
                minimum_pages,
                initial_host_budget,
            );
        }
        let complete_geometry = selected_ranks
            .iter()
            .all(|rank| rank.state_row_unit_bytes > 0 && !rank.kv_planes.is_empty());
        if !complete_geometry {
            let mem = cfg.memory_bytes.unwrap_or(0);
            let host_future = mem
                .checked_add(self.input_window_bytes)
                .and_then(|n| n.checked_add(self.source_window_bytes))
                .ok_or_else(|| invalid("prefix cache host memory overflows"))?;
            return Ok(PrefixCachePlan {
                codec_profile: None,
                device_bytes: 0,
                offload_host: mem,
                tier_host: mem,
                host_future,
            });
        }
        let mut geometry = Vec::with_capacity(selected_ranks.len());
        for rank in selected_ranks {
            let row_name = if rank.state_row_name.is_empty() {
                "state_pool".to_owned()
            } else {
                rank.state_row_name.clone()
            };
            let mut planes: Vec<Plane> = rank
                .kv_planes
                .iter()
                .map(|plane| Plane {
                    name: plane.name.clone(),
                    address: 0,
                    unit_bytes: plane.unit_bytes,
                })
                .collect();
            planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            let geom = CacheGeometry {
                placement: cfg.compression,
                codec_fields: if cfg.compression == crate::offload::KvCompression::Off {
                    Vec::new()
                } else {
                    rank.codec_fields.clone()
                },
                snapshot_pages: Vec::new(),
                page_tokens: self.logical_page_tokens,
                page_capacity: 1,
                row_capacity: execution_rows.max(1),
                row: Plane {
                    name: row_name,
                    address: 0,
                    unit_bytes: rank.state_row_unit_bytes,
                },
                planes,
            };
            geom.validate()?;
            geometry.push(geom);
        }
        plan_prefix_cache_overhead(
            cfg,
            &geometry,
            selected_ranks.len(),
            active as usize,
            self.input_window_bytes,
            self.source_window_bytes,
            shard,
            integrated,
            max_seq_pages,
            minimum_pages,
            initial_host_budget,
        )
    }

    /// Minimum device-memory bytes required on one rank before serving starts (excluding serving
    /// headroom, host-level Engram/prefix-cache allocations, and any implicit integrated
    /// host/system reserve).
    ///
    /// When `integrated` is true, fixed mapped-host allocations share unified DRAM with device
    /// allocations and `async_host_ram` is ignored because integrated `AsyncTransfer` host pools
    /// auto-clamp to remaining unified DRAM. When `integrated` is false,
    /// `total_fixed_mapped_host_bytes` contributes only its GPU page tables (`ceil(bytes / 512)`)
    /// and `async_host_ram` bounds discrete `AsyncTransfer` reserves.
    pub fn min_rank_device_bytes(
        &self,
        rank: &RankMemoryProfile,
        options: &LoadOptions,
        integrated: bool,
        local_ranks: usize,
        total_fixed_mapped_host_bytes: u64,
        async_host_ram: MemorySnapshot,
    ) -> Result<u64> {
        Ok(self
            .rank_minimums(
                rank,
                options,
                integrated,
                local_ranks,
                total_fixed_mapped_host_bytes,
                async_host_ram,
                None,
            )?
            .total())
    }

    fn rank_minimums(
        &self,
        rank: &RankMemoryProfile,
        options: &LoadOptions,
        integrated: bool,
        local_ranks: usize,
        total_fixed_mapped_host_bytes: u64,
        async_host_ram: MemorySnapshot,
        preferred_tokens: Option<u64>,
    ) -> Result<RankMinimums> {
        let context_overhead = pre_context_overhead_bytes(self.architecture, rank.uses_tma);
        let fixed = if integrated {
            rank.fixed_device_bytes
                .saturating_add(rank.fixed_mapped_host_bytes)
                .saturating_add(context_overhead)
        } else {
            rank.fixed_device_bytes
                .saturating_add(context_overhead)
                .saturating_add(total_fixed_mapped_host_bytes.div_ceil(512))
        };
        let min_pools = Self::min_device_pool_bytes(rank)?;
        let cache = self.min_cache_requirement(rank, integrated, options, preferred_tokens)?;
        let min_cache = cache.total_bytes()?;
        let async_budget = if integrated {
            async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                0,
                0,
                1,
                options.pool_ram_limit,
                true,
            )
        } else {
            async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                async_host_ram.free,
                async_host_ram.total,
                local_ranks.max(1),
                options.pool_ram_limit,
                false,
            )
        };
        Ok(RankMinimums {
            fixed,
            min_pools,
            min_cache,
            state_bytes: cache.state_bytes,
            execution_rows: cache.execution_rows,
            minimum_pages: cache.minimum_pages,
            async_reserve: async_budget.device_reserve,
        })
    }

    /// Evaluate pre-context memory and pool feasibility on one host's local `devices` and
    /// `host_ram`.
    pub fn check_feasibility(
        &self,
        devices: &[DeviceCapability],
        host_ram: MemorySnapshot,
        requested_rank: Option<u32>,
        options: &LoadOptions,
    ) -> Result<Feasibility> {
        let result =
            check_deployment_feasibility(self, devices, host_ram, requested_rank, options, None)?;
        if options.max_concurrency.is_none()
            && self.max_active > 1
            && matches!(result, Feasibility::Infeasible { .. })
        {
            // The loader fits automatic concurrency against live memory. Reject a deployment
            // here only if even its single-request footprint exceeds the pre-context budget.
            let single = LoadOptions {
                max_concurrency: Some(1),
                ..options.clone()
            };
            return check_deployment_feasibility(self, devices, host_ram, requested_rank, &single, None);
        }
        Ok(result)
    }

    fn effective_active(&self, options: &LoadOptions) -> u64 {
        options
            .max_concurrency
            .map(|n| n as u64)
            .unwrap_or(self.max_active)
            .clamp(1, self.max_active.max(1))
    }

    /// Minimum physical cache requirements (execution state rows + minimum KV pages) required on
    /// `rank` under `options`, computed via the shared `memory.rs` planning helper.
    fn min_cache_requirement(
        &self,
        rank: &RankMemoryProfile,
        integrated: bool,
        options: &LoadOptions,
        preferred_tokens: Option<u64>,
    ) -> Result<MinCacheRequirement> {
        let active = self.effective_active(options);
        let speculating = options.mtp_draft_tokens != Some(0) && self.max_draft_tokens > 0;
        let rows_per_request = if speculating {
            self.spec_state_rows_per_request
        } else {
            self.plain_state_rows_per_request
        }
        .max(1);
        let draft_page_offset = if speculating {
            self.spec_draft_page_offset
        } else {
            self.plain_draft_page_offset
        };
        min_cache_requirement(
            options.kv_cache_limit,
            integrated,
            self.max_sequence_tokens,
            active,
            rows_per_request,
            self.page_tokens,
            self.logical_page_tokens,
            draft_page_offset,
            rank.state_row_unit_bytes,
            rank.state_row_alignment,
            rank.state_row_maximum,
            &rank.kv_planes,
            preferred_tokens,
        )
    }
}

fn aligned_engram_plane_bytes(nbytes: u64) -> Result<u64> {
    if nbytes == 0 {
        return Ok(0);
    }
    nbytes
        .checked_next_multiple_of(4096)
        .map(|n| n.max(4096))
        .ok_or_else(|| invalid("resident embedding plane exceeds host range"))
}

fn rank_engram_max_tokens(rank: &pwire::RankBody) -> u64 {
    rank.execution
        .as_ref()
        .map(|exec| {
            exec.graphs
                .iter()
                .filter(|g| {
                    crate::execution::GraphKind::try_from(g.kind.as_str())
                        .is_ok_and(crate::engram::consumes)
                })
                .map(|g| g.packed_tokens())
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

fn table_full_heads(table: &pwire::EngramTable) -> u64 {
    match table
        .hash
        .as_ref()
        .and_then(|h| pwire::engram_hash::Method::try_from(h.method).ok())
    {
        Some(pwire::engram_hash::Method::XorModulo) => 24,
        Some(pwire::engram_hash::Method::EosXorModulo) => 16,
        Some(pwire::engram_hash::Method::Identity) => 1,
        _ => 0,
    }
}

fn rank_engram_heads(rank: &pwire::RankBody, table: &pwire::EngramTable) -> u64 {
    if let Some(cols) = rank
        .execution
        .as_ref()
        .and_then(|exec| exec.buffers.iter().find(|b| b.name == table.hash_buffer))
        .and_then(|buf| buf.shape.get(1).copied())
    {
        return cols;
    }
    table_full_heads(table)
}

fn table_staging_bytes(
    weight_row_bytes: u64,
    scale_row_bytes: Option<u64>,
    heads: u64,
    max_tokens: u64,
) -> Result<u64> {
    if heads == 0 || max_tokens == 0 {
        return Ok(0);
    }
    let row_bytes = weight_row_bytes
        .checked_add(scale_row_bytes.unwrap_or(0))
        .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))?;
    let payload = row_bytes
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(max_tokens))
        .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))?;
    // Matches `engram::staging_bytes` (`STAGING_FRAMES = 2`, 4-byte readiness slot per frame).
    payload
        .checked_add(4)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))
}

fn table_prefetch_queue_bytes(rank: &pwire::RankBody, table: &pwire::EngramTable) -> Result<u64> {
    if table.prefetch_buffer.is_empty() {
        return Ok(0);
    }
    let cap = rank
        .execution
        .as_ref()
        .and_then(|exec| exec.buffers.iter().find(|b| b.name == table.prefetch_buffer))
        .and_then(|buf| buf.shape.first().copied())
        .unwrap_or(0)
        .saturating_sub(2);
    cap.checked_mul(std::mem::size_of::<i64>() as u64)
        .ok_or_else(|| invalid("embedding prefetch queue exceeds the memory budget"))
}

fn extract_engram_profile(
    engram: Option<&pwire::Engram>,
    ranks: &[pwire::RankBody],
    rank_profiles: &mut [RankMemoryProfile],
) -> Result<EngramMemoryProfile> {
    let Some(catalog) = engram.filter(|e| !e.tables.is_empty()) else {
        return Ok(EngramMemoryProfile::default());
    };
    let partitioned = catalog.tables.iter().any(|t| !t.shards.is_empty());
    let mut profile = EngramMemoryProfile {
        has_tables: true,
        ..Default::default()
    };
    let max_tokens_all_ranks = ranks
        .iter()
        .map(rank_engram_max_tokens)
        .max()
        .unwrap_or(0);

    for table in &catalog.tables {
        let (weight_row_bytes, scale_row_bytes) =
            super::engram::table_row_bytes(table.encoding, table.embedding_width)?;
        if scale_row_bytes.is_some() {
            profile.has_scale_planes = true;
        }
        let unpartitioned_weight_raw = table
            .weights
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .map(|s| s.nbytes)
            .unwrap_or_else(|| table.rows.saturating_mul(weight_row_bytes));
        let unpartitioned_weight = aligned_engram_plane_bytes(unpartitioned_weight_raw)?;
        let unpartitioned_scale = match scale_row_bytes {
            Some(sr) => {
                let raw = table
                    .scales
                    .as_ref()
                    .and_then(|u| u.slice.as_ref())
                    .map(|s| s.nbytes)
                    .unwrap_or_else(|| table.rows.saturating_mul(sr));
                aligned_engram_plane_bytes(raw)?
            }
            None => 0,
        };

        if !partitioned {
            profile.shared_weight_bytes = profile
                .shared_weight_bytes
                .checked_add(unpartitioned_weight)
                .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?;
            profile.shared_scale_bytes = profile
                .shared_scale_bytes
                .checked_add(unpartitioned_scale)
                .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?;
            if let Some(first_rank) = ranks.first() {
                let heads = rank_engram_heads(first_rank, table);
                let full_heads = table_full_heads(table);
                let per_rank = full_heads > 0 && heads < full_heads;
                if per_rank {
                    // Unpartitioned compact tables (`per_rank = true`, `table_heads < full_heads`)
                    // share resident weight/scale storage across local ranks but allocate one
                    // staging buffer and advisory prefetch queue lane per participating local rank.
                    for (rank, rank_profile) in ranks.iter().zip(rank_profiles.iter_mut()) {
                        let rank_heads = rank_engram_heads(rank, table);
                        let staging = table_staging_bytes(
                            weight_row_bytes,
                            scale_row_bytes,
                            rank_heads,
                            max_tokens_all_ranks,
                        )?;
                        rank_profile.engram.staging_bytes = rank_profile
                            .engram
                            .staging_bytes
                            .checked_add(staging)
                            .ok_or_else(|| {
                                invalid("embedding staging exceeds the memory budget")
                            })?;
                        let prefetch = table_prefetch_queue_bytes(rank, table)?;
                        rank_profile.engram.prefetch_queue_bytes = rank_profile
                            .engram
                            .prefetch_queue_bytes
                            .checked_add(prefetch)
                            .ok_or_else(|| {
                                invalid("embedding prefetch queue exceeds the memory budget")
                            })?;
                    }
                } else {
                    let staging = table_staging_bytes(
                        weight_row_bytes,
                        scale_row_bytes,
                        heads,
                        max_tokens_all_ranks,
                    )?;
                    profile.shared_staging_bytes = profile
                        .shared_staging_bytes
                        .checked_add(staging)
                        .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))?;
                    let prefetch = table_prefetch_queue_bytes(first_rank, table)?;
                    profile.shared_prefetch_queue_bytes = profile
                        .shared_prefetch_queue_bytes
                        .checked_add(prefetch)
                        .ok_or_else(|| {
                            invalid("embedding prefetch queue exceeds the memory budget")
                        })?;
                }
            }
        } else {
            for (rank, rank_profile) in ranks.iter().zip(rank_profiles.iter_mut()) {
                let (rank_weight, rank_scale) = if table.shards.is_empty() {
                    (unpartitioned_weight, unpartitioned_scale)
                } else {
                    let mut raw_weight = 0u64;
                    let mut raw_scale = 0u64;
                    for shard in table.shards.iter().filter(|s| s.rank == rank.rank) {
                        let w = shard
                            .weights
                            .as_ref()
                            .and_then(|u| u.slice.as_ref())
                            .map(|s| s.nbytes)
                            .unwrap_or_else(|| shard.rows.saturating_mul(weight_row_bytes));
                        raw_weight = raw_weight.checked_add(w).ok_or_else(|| {
                            invalid("resident embedding tables exceed the memory budget")
                        })?;
                        if let Some(sr) = scale_row_bytes {
                            let s = shard
                                .scales
                                .as_ref()
                                .and_then(|u| u.slice.as_ref())
                                .map(|s| s.nbytes)
                                .unwrap_or_else(|| shard.rows.saturating_mul(sr));
                            raw_scale = raw_scale.checked_add(s).ok_or_else(|| {
                                invalid("resident embedding tables exceed the memory budget")
                            })?;
                        }
                    }
                    (
                        aligned_engram_plane_bytes(raw_weight)?,
                        aligned_engram_plane_bytes(raw_scale)?,
                    )
                };
                rank_profile.engram.weight_bytes = rank_profile
                    .engram
                    .weight_bytes
                    .checked_add(rank_weight)
                    .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?;
                rank_profile.engram.scale_bytes = rank_profile
                    .engram
                    .scale_bytes
                    .checked_add(rank_scale)
                    .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?;
                let heads = rank_engram_heads(rank, table);
                let tokens = rank_engram_max_tokens(rank);
                let staging = table_staging_bytes(weight_row_bytes, scale_row_bytes, heads, tokens)?;
                rank_profile.engram.staging_bytes = rank_profile
                    .engram
                    .staging_bytes
                    .checked_add(staging)
                    .ok_or_else(|| invalid("embedding staging exceeds the memory budget"))?;
                let prefetch = table_prefetch_queue_bytes(rank, table)?;
                rank_profile.engram.prefetch_queue_bytes = rank_profile
                    .engram
                    .prefetch_queue_bytes
                    .checked_add(prefetch)
                    .ok_or_else(|| invalid("embedding prefetch queue exceeds the memory budget"))?;
            }
        }
    }
    Ok(profile)
}

fn rank_codec_fields(
    rank: &pwire::RankBody,
    layout: &rwire::CodecLayout,
) -> Option<Vec<CodecField>> {
    if layout.revision != 1 {
        return None;
    }
    let buffers: HashMap<_, _> = rank
        .execution
        .as_ref()?
        .buffers
        .iter()
        .map(|buffer| (buffer.name.as_str(), buffer))
        .collect();
    let units: HashMap<_, _> = rank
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

fn is_weight_payload(source: Option<&pwire::PayloadUse>) -> bool {
    source.is_some_and(|use_| {
        matches!(
            pwire::PayloadRole::try_from(use_.role),
            Ok(pwire::PayloadRole::Weights | pwire::PayloadRole::TunedWeights)
        )
    })
}

#[derive(Clone, Copy, Debug)]
struct RankMinimums {
    fixed: u64,
    min_pools: u64,
    min_cache: u64,
    state_bytes: u64,
    execution_rows: u64,
    minimum_pages: u64,
    async_reserve: u64,
}

#[derive(Clone, Copy, Debug)]
struct KvTargetBytes {
    pinned: u64,
    /// Bytes of replicated planes, whose host-VMM tier one physical allocation backs for
    /// every local rank unless continuation snapshot rows alias it.
    replicated: u64,
    /// Bytes of replicated planes that continuation snapshot rows can alias.
    replicated_aliasable: u64,
    total: u64,
}

fn kv_plane_bytes(plane: &KvPlaneBounds, pages: u64) -> Result<u64> {
    let align = plane.alignment.max(1);
    pages
        .checked_mul(plane.unit_bytes)
        .and_then(|n| n.checked_next_multiple_of(align))
        .ok_or_else(|| invalid("KV cache target overflows address space"))
}

fn target_kv_bytes_for_tokens(
    rank: &RankMemoryProfile,
    page_tokens: u64,
    target_tokens: NonZeroU64,
) -> Result<KvTargetBytes> {
    let target_pages = target_tokens.get().div_ceil(page_tokens.max(1));
    let largest = rank.kv_planes.iter().map(|p| p.unit_bytes).max().unwrap_or(0);
    let largest_count = rank
        .kv_planes
        .iter()
        .filter(|p| p.unit_bytes == largest)
        .count() as u64;
    let page_bytes: u64 = rank.kv_planes.iter().map(|p| p.unit_bytes).sum();
    let mut pinned = 0u64;
    let mut spillable = 0u64;
    let mut replicated = 0u64;
    let mut replicated_aliasable = 0u64;
    for plane in &rank.kv_planes {
        let need = kv_plane_bytes(plane, target_pages)?;
        let bucket = if plane.pin_in_device {
            &mut pinned
        } else {
            &mut spillable
        };
        *bucket = bucket
            .checked_add(need)
            .ok_or_else(|| invalid("KV cache target overflows address space"))?;
        if plane.replicated && !plane.pin_in_device {
            replicated = replicated
                .checked_add(need)
                .ok_or_else(|| invalid("KV cache target overflows address space"))?;
            if rank.state_row_unit_bytes > 0
                && alias_plane(
                    plane.unit_bytes,
                    largest,
                    largest_count,
                    rank.state_row_unit_bytes,
                    page_bytes,
                    rank.state_row_alignment.max(1),
                )
            {
                replicated_aliasable = replicated_aliasable
                    .checked_add(need)
                    .ok_or_else(|| invalid("KV cache target overflows address space"))?;
            }
        }
    }
    let total = pinned
        .checked_add(spillable)
        .ok_or_else(|| invalid("KV cache target overflows address space"))?;
    Ok(KvTargetBytes {
        pinned,
        replicated,
        replicated_aliasable,
        total,
    })
}

/// Largest KV byte span that continuation snapshot rows above `execution_rows` alias on
/// `rank`, as cache layout maps rows onto KV planes.
fn snapshot_alias_bytes(rank: &RankMemoryProfile, execution_rows: u64) -> Result<u64> {
    let alignment = rank.state_row_alignment.max(1);
    let aligned_rows = |rows: u64| {
        rows.checked_mul(rank.state_row_unit_bytes)
            .and_then(|n| n.checked_next_multiple_of(alignment))
            .ok_or_else(|| invalid("continuation row extent overflows address space"))
    };
    Ok(aligned_rows(rank.state_row_maximum)?.saturating_sub(aligned_rows(execution_rows)?))
}

impl RankMinimums {
    fn total(self) -> u64 {
        self.fixed
            .saturating_add(self.min_pools)
            .saturating_add(self.min_cache)
            .saturating_add(self.async_reserve)
    }
}

/// Scope of a pre-context feasibility rejection on one host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfeasibilityScope {
    /// Rejection applies to the whole host (shared integrated DRAM, host RAM for fixed
    /// mapped-host weights, missing deployment rank, or insufficient local device count).
    Host,
    /// Rejection applies to one or more specific target GPUs on the host.
    Device,
}

/// Result of pre-context deployment feasibility checking on one host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feasibility {
    Feasible,
    Infeasible {
        scope: InfeasibilityScope,
        reason: String,
    },
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn check_device_pool_minimums(
    rank: &RankMemoryProfile,
    avail_after_async: u64,
    min_cache: u64,
    device_total: u64,
    pool_vram_limit: Option<super::PoolMemoryLimit>,
) -> Option<String> {
    if rank.device_pools.is_empty() {
        return None;
    }
    let mut rem = avail_after_async;
    for (idx, pool) in rank.device_pools.iter().enumerate() {
        let later_mins: u64 = rank.device_pools[idx + 1..]
            .iter()
            .fold(0u64, |acc, later| acc.saturating_add(later.min_bytes));
        let chosen = match size_device_pool_step(
            rem,
            min_cache,
            min_cache, // Pre-context selection checks mandatory capacity only.
            later_mins,
            device_total,
            pool.min_bytes,
            pool.max_bytes,
            pool.alignment,
            pool_vram_limit,
        ) {
            Ok(chosen) => chosen,
            Err(chosen) => {
                return Some(format!(
                    "rank {} device pool requires >= {}, cap/memory allows {}",
                    rank.rank,
                    format_gib(pool.min_bytes),
                    format_gib(chosen),
                ));
            }
        };
        rem = rem.saturating_sub(chosen);
    }
    None
}

fn check_deployment_feasibility(
    cap: &DeploymentCapabilities,
    devices: &[DeviceCapability],
    host_ram: MemorySnapshot,
    requested_rank: Option<u32>,
    options: &LoadOptions,
    preferred_tokens: Option<u64>,
) -> Result<Feasibility> {
    options
        .prefix_cache
        .validate_compression()
        .map_err(|error| invalid(error.to_string()))?;
    if devices.is_empty() {
        return Ok(Feasibility::Feasible);
    }
    let host_prefix = requested_rank.map_or(String::new(), |rank| format!("rank {rank} "));
    let selected_ranks = match cap.selected_ranks_for_host(requested_rank) {
        Ok(ranks) => ranks,
        Err(reason) => {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason,
            });
        }
    };
    if devices.len() < selected_ranks.len() {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}requires {} devices, but only {} were provided",
                selected_ranks.len(),
                devices.len()
            ),
        });
    }
    for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
        if dev.architecture != cap.architecture {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} targets SM{}.{}, device is SM{}.{}",
                    rank.rank,
                    cap.architecture[0],
                    cap.architecture[1],
                    dev.architecture[0],
                    dev.architecture[1],
                ),
            });
        }
    }
    let headroom = cap.serving_headroom_bytes();
    let discrete_ranks = devices
        .iter()
        .take(selected_ranks.len())
        .filter(|d| !d.integrated)
        .count();
    let integrated_count = devices
        .iter()
        .take(selected_ranks.len())
        .filter(|d| d.integrated)
        .count();
    let any_integrated = integrated_count > 0;
    if options.kv_cache_extend == KvCacheExtend::Ram && any_integrated {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}--kv-cache-extend ram requires discrete GPUs with host-backed CUDA VMM support"
            ),
        });
    }
    let active = cap.effective_active(options);
    if let KvCacheExtend::Tokens(target_tokens) = options.kv_cache_extend {
        let logical_page_tokens = cap.logical_page_tokens.max(1);
        let target_pages = target_tokens.get().div_ceil(logical_page_tokens);
        let virtual_pages = selected_ranks
            .iter()
            .flat_map(|r| &r.kv_planes)
            .map(|p| p.maximum)
            .min()
            .unwrap_or(0);
        if virtual_pages > 0 && target_pages > virtual_pages {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "{host_prefix}--kv-cache-extend {target_tokens} ({target_pages} pages) exceeds prepared KV virtual extent ({virtual_pages} pages)"
                ),
            });
        }
        let speculating = options.mtp_draft_tokens != Some(0) && cap.max_draft_tokens > 0;
        let draft_page_offset = if speculating {
            cap.spec_draft_page_offset
        } else {
            cap.plain_draft_page_offset
        };
        let ceiling_pages = match options.kv_cache_limit {
            KvCacheLimit::Memory => None,
            KvCacheLimit::Auto if !any_integrated => None,
            KvCacheLimit::Tokens(tokens) => Some(tokens.get() / logical_page_tokens),
            KvCacheLimit::Context => Some(
                cap.max_sequence_tokens
                    .div_ceil(logical_page_tokens)
                    .saturating_add(draft_page_offset.saturating_mul(active)),
            ),
            KvCacheLimit::Concurrency | KvCacheLimit::Auto => Some(
                cap.max_sequence_tokens
                    .div_ceil(logical_page_tokens)
                    .saturating_mul(active)
                    .saturating_add(draft_page_offset.saturating_mul(active)),
            ),
        };
        if let Some(limit_pages) = ceiling_pages
            && target_pages > limit_pages
        {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "{host_prefix}--kv-cache-extend {target_tokens} ({target_pages} pages) exceeds --kv-cache-limit ({limit_pages} pages)"
                ),
            });
        }
    }
    let engram_plan = match cap.plan_engram_for_ranks(&selected_ranks, any_integrated, options) {
        Ok(plan) => plan,
        Err(err) => {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason: format!("{host_prefix}{err}"),
            });
        }
    };

    // Shared unified-DRAM feasibility across all local integrated GPUs, matching `memory.rs`.
    if integrated_count > 0 {
        let mut shared_fixed = engram_plan.total_bytes;
        let mut shared_min_total = engram_plan.total_bytes;
        let mut shared_memory: Option<MemorySnapshot> = None;
        let mut integrated_ranks = Vec::with_capacity(integrated_count);
        let mut integrated_execution_rows = 1u64;
        let mut integrated_minimum_pages = 1u64;

        for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
            if !dev.integrated {
                continue;
            }
            shared_memory = Some(match shared_memory {
                None => dev.memory,
                Some(prev) => MemorySnapshot {
                    free: prev.free.min(dev.memory.free),
                    total: prev.total.min(dev.memory.total),
                },
            });
            let mins = match cap.rank_minimums(rank, options, true, 1, 0, MemorySnapshot::default(), preferred_tokens)
            {
                Ok(mins) => mins,
                Err(err) => {
                    return Ok(Feasibility::Infeasible {
                        scope: InfeasibilityScope::Host,
                        reason: format!("{host_prefix}{err}"),
                    });
                }
            };
            shared_fixed = shared_fixed.saturating_add(mins.fixed);
            shared_min_total = shared_min_total.saturating_add(mins.total());
            integrated_execution_rows = integrated_execution_rows.max(mins.execution_rows);
            integrated_minimum_pages = integrated_minimum_pages.max(mins.minimum_pages);
            integrated_ranks.push((rank, dev, mins.min_pools, mins.min_cache, mins.state_bytes));
        }

        let memory = shared_memory.unwrap();
        let Some(post_load_free) = memory.free.min(memory.total).checked_sub(shared_fixed) else {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason: format!(
                    "{host_prefix}needs {} > {} free unified memory",
                    format_gib(shared_min_total),
                    format_gib(memory.free.min(memory.total)),
                ),
            });
        };
        let post_load_memory = MemorySnapshot {
            free: post_load_free,
            total: memory.total,
        };
        let offload_plan = match cap.plan_prefix_cache_for_ranks(
            &selected_ranks,
            active,
            integrated_execution_rows,
            integrated_minimum_pages,
            true,
            options,
            |future| {
                Ok(integrated_offload_host_budget(
                    post_load_memory,
                    shared_fixed,
                    options.memory_limit,
                    future,
                ))
            },
        ) {
            Ok(plan) => plan,
            Err(err) => {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!("{host_prefix}{err}"),
                });
            }
        };
        let future = offload_plan
            .device_bytes
            .saturating_mul(integrated_count as u64)
            .saturating_add(offload_plan.host_future);
        shared_min_total = shared_min_total.saturating_add(future);
        let avail_after_fixed = match limited_budget(
            post_load_memory,
            shared_fixed,
            options.memory_limit,
            headroom,
            true,
            future,
        ) {
            Ok(avail) => avail,
            Err(_) => {
                let budget_cap = options
                    .memory_limit
                    .and_then(|l| l.occupied_bytes(memory.total))
                    .unwrap_or(memory.free);
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!(
                        "{host_prefix}needs {} > {} unified budget",
                        format_gib(shared_min_total),
                        format_gib(budget_cap),
                    ),
                });
            }
        };
        // Match `memory.rs`: apply `limited_budget` and divide across local integrated ranks
        // before computing `AsyncTransfer` reserves and checking `DEVICE_POOL` minimums.
        let per_rank_avail = avail_after_fixed / (integrated_count as u64);
        for (rank, dev, min_pools, min_cache, state_bytes) in integrated_ranks {
            let ram_avail = per_rank_avail.saturating_sub(min_cache.saturating_add(min_pools));
            let async_budget = async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                ram_avail,
                if host_ram.total > 0 {
                    host_ram.total
                } else {
                    dev.memory.total
                },
                1,
                options.pool_ram_limit,
                true,
            );
            let post_fixed_needed = min_pools
                .saturating_add(min_cache)
                .saturating_add(async_budget.device_reserve);
            if post_fixed_needed > per_rank_avail {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!(
                        "{host_prefix}needs {} > {} available unified memory",
                        format_gib(
                            shared_fixed
                                .saturating_add(future)
                                .saturating_add(
                                    post_fixed_needed.saturating_mul(integrated_count as u64)
                                )
                        ),
                        format_gib(
                            shared_fixed
                                .saturating_add(future)
                                .saturating_add(avail_after_fixed)
                        ),
                    ),
                });
            }
            if let Some(reason) = check_device_pool_minimums(
                rank,
                per_rank_avail.saturating_sub(async_budget.device_reserve),
                min_cache,
                dev.memory.total,
                options.pool_vram_limit,
            ) {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason,
                });
            }
            if let KvCacheExtend::Tokens(target_tokens) = options.kv_cache_extend
                && !rank.kv_planes.is_empty()
            {
                let target_kv = target_kv_bytes_for_tokens(
                    rank,
                    cap.logical_page_tokens.max(1),
                    target_tokens,
                )?;
                let max_unified_for_kv = per_rank_avail
                    .saturating_sub(async_budget.device_reserve)
                    .saturating_sub(min_pools)
                    .saturating_sub(state_bytes);
                if max_unified_for_kv < target_kv.total {
                    return Ok(Feasibility::Infeasible {
                        scope: InfeasibilityScope::Host,
                        reason: format!(
                            "{host_prefix}rank {} --kv-cache-extend {target_tokens} needs {} KV backing > {} available unified memory",
                            rank.rank,
                            format_gib(target_kv.total),
                            format_gib(max_unified_for_kv),
                        ),
                    });
                }
            }
        }
    }

    if discrete_ranks == 0 {
        return Ok(Feasibility::Feasible);
    }

    // Aggregate fixed `MappedHost`, Engram host memory, and prefix-cache/input host reservations
    // across all local discrete ranks before per-rank VRAM checks, and subtract those host bytes
    // from the RAM available to async transfers.
    let total_fixed_mapped_host = selected_ranks
        .iter()
        .zip(devices.iter())
        .filter(|(_, dev)| !dev.integrated)
        .fold(0u64, |acc, (rank, _)| {
            acc.saturating_add(rank.fixed_mapped_host_bytes)
        });
    if host_ram.total > 0 && total_fixed_mapped_host > host_ram.free {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}needs {} fixed mapped host memory > {} available host RAM",
                format_gib(total_fixed_mapped_host),
                format_gib(host_ram.free),
            ),
        });
    }
    let mut discrete_execution_rows = 1u64;
    let mut discrete_minimum_pages = 1u64;
    for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
        if dev.integrated {
            continue;
        }
        let cache = match cap.min_cache_requirement(rank, false, options, preferred_tokens) {
            Ok(cache) => cache,
            Err(err) => {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    reason: format!("rank {} {err}", rank.rank),
                });
            }
        };
        discrete_execution_rows = discrete_execution_rows.max(cache.execution_rows);
        discrete_minimum_pages = discrete_minimum_pages.max(cache.minimum_pages);
    }
    let host_after_fixed = host_ram
        .free
        .saturating_sub(total_fixed_mapped_host)
        .saturating_sub(engram_plan.total_bytes);
    let offload_plan = match cap.plan_prefix_cache_for_ranks(
        &selected_ranks,
        active,
        discrete_execution_rows,
        discrete_minimum_pages,
        false,
        options,
        |future| {
            Ok(if host_ram.total > 0 {
                flare_selene::offload::host_pool_budget_from(
                    host_after_fixed,
                    host_ram.total,
                    future,
                    true,
                )
            } else {
                u64::MAX
            })
        },
    ) {
        Ok(plan) => plan,
        Err(err) => {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason: format!("{host_prefix}{err}"),
            });
        }
    };
    let total_host_required = total_fixed_mapped_host
        .saturating_add(engram_plan.total_bytes)
        .saturating_add(offload_plan.host_future);
    if host_ram.total > 0 && total_host_required > host_ram.free {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}needs {} host memory (mapped host {}, embedding tables {}, prefix cache/inputs {}) > {} available host RAM",
                format_gib(total_host_required),
                format_gib(total_fixed_mapped_host),
                format_gib(engram_plan.total_bytes),
                format_gib(offload_plan.host_future),
                format_gib(host_ram.free),
            ),
        });
    }
    let async_host_ram = MemorySnapshot {
        free: flare_selene::offload::host_pool_budget_from(
            host_after_fixed,
            host_ram.total,
            offload_plan.host_future,
            options.pool_ram_limit.is_none(),
        ),
        total: host_ram.total,
    };
    let pinned_host_for_pt = total_fixed_mapped_host.saturating_add(engram_plan.staging_bytes);
    // Host RAM for `--kv-cache-extend <TOKENS>` KV bytes beyond each rank's VRAM: rank-private
    // planes count on every local rank, replicated planes once for the whole host.
    let mut kv_host_private = 0u64;
    let mut kv_host_replicated = 0u64;

    // Per-rank feasibility for discrete GPUs.
    for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
        if dev.integrated {
            continue;
        }
        let mins = match cap.rank_minimums(
            rank,
            options,
            false,
            discrete_ranks.max(1),
            pinned_host_for_pt,
            async_host_ram,
            preferred_tokens,
        ) {
            Ok(mins) => mins,
            Err(err) => {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    reason: format!("rank {} {err}", rank.rank),
                });
            }
        };
        let Some(post_load_free) = dev.memory.free.min(dev.memory.total).checked_sub(mins.fixed)
        else {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} needs {} > {} free",
                    rank.rank,
                    format_gib(mins.total().saturating_add(offload_plan.device_bytes)),
                    format_gib(dev.memory.free.min(dev.memory.total)),
                ),
            });
        };
        let post_load_memory = MemorySnapshot {
            free: post_load_free,
            total: dev.memory.total,
        };
        let avail_after_fixed = match limited_budget(
            post_load_memory,
            mins.fixed,
            options.memory_limit,
            headroom,
            false,
            offload_plan.device_bytes,
        ) {
            Ok(avail) => avail,
            Err(_) => {
                let budget_cap = options
                    .memory_limit
                    .and_then(|l| l.occupied_bytes(dev.memory.total))
                    .unwrap_or(dev.memory.free);
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    reason: format!(
                        "rank {} needs {} > {} budget",
                        rank.rank,
                        format_gib(mins.total().saturating_add(offload_plan.device_bytes)),
                        format_gib(budget_cap),
                    ),
                });
            }
        };
        let post_fixed_needed = mins
            .min_pools
            .saturating_add(mins.min_cache)
            .saturating_add(mins.async_reserve);
        if post_fixed_needed > avail_after_fixed {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} needs {} > {} available",
                    rank.rank,
                    format_gib(
                        mins.fixed
                            .saturating_add(offload_plan.device_bytes)
                            .saturating_add(post_fixed_needed)
                    ),
                    format_gib(
                        mins.fixed
                            .saturating_add(offload_plan.device_bytes)
                            .saturating_add(avail_after_fixed)
                    ),
                ),
            });
        }
        if let Some(reason) = check_device_pool_minimums(
            rank,
            avail_after_fixed.saturating_sub(mins.async_reserve),
            mins.min_cache,
            dev.memory.total,
            options.pool_vram_limit,
        ) {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason,
            });
        }
        if let KvCacheExtend::Tokens(target_tokens) = options.kv_cache_extend
            && !rank.kv_planes.is_empty()
        {
            let page_tokens = cap.logical_page_tokens.max(1);
            let target_pages = target_tokens.get().div_ceil(page_tokens);
            let target_kv = target_kv_bytes_for_tokens(rank, page_tokens, target_tokens)?;
            let max_vram_for_kv = avail_after_fixed
                .saturating_sub(mins.async_reserve)
                .saturating_sub(mins.min_pools)
                .saturating_sub(mins.state_bytes);
            let spillable_min_kv_bytes = if target_pages > mins.minimum_pages {
                rank.kv_planes
                    .iter()
                    .filter(|plane| !plane.pin_in_device)
                    .try_fold(0u64, |acc, plane| {
                        acc.checked_add(kv_plane_bytes(plane, mins.minimum_pages)?)
                            .ok_or_else(|| invalid("KV cache target overflows address space"))
                    })?
            } else {
                0
            };
            let required_device_kv = target_kv
                .pinned
                .checked_add(spillable_min_kv_bytes)
                .ok_or_else(|| invalid("KV cache target overflows address space"))?;
            if required_device_kv > max_vram_for_kv {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    reason: format!(
                        "rank {} --kv-cache-extend {target_tokens} needs {} device KV backing ({} pinned device KV backing + {} minimum spillable KV) > {} available VRAM",
                        rank.rank,
                        format_gib(required_device_kv),
                        format_gib(target_kv.pinned),
                        format_gib(spillable_min_kv_bytes),
                        format_gib(max_vram_for_kv),
                    ),
                });
            }
            // Device pages hold every plane alike, so replicated planes spill in proportion
            // to their share of the spillable bytes.
            let spill = target_kv.total.saturating_sub(max_vram_for_kv);
            let spillable = target_kv.total - target_kv.pinned;
            let spill_share = |bytes: u64| {
                if spill == 0 {
                    0
                } else {
                    (u128::from(spill) * u128::from(bytes) / u128::from(spillable)) as u64
                }
            };
            // Snapshot rows alias the highest pages of eligible planes, which spill first, and
            // loading keeps snapshot-aliased host chunks per rank. Charging the whole alias
            // span to replicated planes bounds per-rank host bytes from above.
            let snapshot_aliased = spill_share(target_kv.replicated_aliasable)
                .min(snapshot_alias_bytes(rank, mins.execution_rows)?);
            let shared_spill = spill_share(target_kv.replicated) - snapshot_aliased;
            kv_host_private = kv_host_private.saturating_add(spill - shared_spill);
            kv_host_replicated = kv_host_replicated.max(shared_spill);
        }
    }
    if let KvCacheExtend::Tokens(target_tokens) = options.kv_cache_extend
        && host_ram.total > 0
    {
        let host_needed = kv_host_private.saturating_add(kv_host_replicated);
        let host_available = host_ram.free.saturating_sub(total_host_required);
        if host_needed > host_available {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason: format!(
                    "{host_prefix}--kv-cache-extend {target_tokens} needs {} host RAM for KV beyond VRAM > {} available; combined VRAM + host RAM cannot back the target",
                    format_gib(host_needed),
                    format_gib(host_available),
                ),
            });
        }
    }
    Ok(Feasibility::Feasible)
}

fn select_from_matching<'a>(
    mut matching: Vec<&'a DeploymentCapabilities>,
    target_arch: Option<[i32; 2]>,
    allow_multi_tp: bool,
    options: &LoadOptions,
    target_label: &str,
    mut check: impl FnMut(&DeploymentCapabilities, &LoadOptions, Option<u64>) -> Result<Option<String>>,
) -> Result<SelectedDeployment> {
    if let Some(arch) = target_arch {
        let arch_matching: Vec<&DeploymentCapabilities> = matching
            .iter()
            .copied()
            .filter(|c| c.architecture == arch)
            .collect();
        if !arch_matching.is_empty() {
            matching = arch_matching;
        }
    }

    // Check that we are not silently ambiguous across distinct tensor-parallel sizes when the
    // caller did not specify one and provided no device count to resolve it.
    let distinct_tps: std::collections::BTreeSet<u32> =
        matching.iter().map(|c| c.tensor_parallel).collect();
    if !allow_multi_tp && distinct_tps.len() > 1 {
        let available: Vec<u32> = distinct_tps.into_iter().collect();
        return Err(invalid(format!(
            "core holds deployments for multiple tensor-parallel sizes {available:?}; select one with --tensor-parallel or --gpus"
        )));
    }

    // Preserve single-deployment error semantics: when only one deployment matches topology,
    // return it directly so downstream loader diagnostics remain unchanged, except when the
    // caller explicitly disables speculation on an MTP-only core (where `--include-no-mtp` is
    // more actionable than the downstream init-graph error).
    if matching.len() == 1 {
        let only = matching[0];
        if options.mtp_draft_tokens == Some(0) && !only.has_decode_graph {
            return Err(invalid(format!(
                "{}: does not include non-speculative decode graphs (re-export with --include-no-mtp)",
                only.deployment_id
            )));
        }
        return Ok(SelectedDeployment {
            index: only.index,
            deployment_id: only.deployment_id.clone(),
            summary: format!("{} ({})", only.deployment_id, only.mode_label()),
        });
    }

    // Stage 2: Requested runtime capability filters.
    let mut cap_rejections: Vec<String> = Vec::new();
    let mut capable: Vec<&DeploymentCapabilities> = Vec::new();
    for &cand in &matching {
        match cand.check_requested_capabilities(options) {
            Ok(()) => capable.push(cand),
            Err(reason) => cap_rejections.push(reason),
        }
    }
    if capable.is_empty() {
        return Err(invalid(format!(
            "no deployment satisfies the requested serving capabilities ({})",
            cap_rejections.join("; ")
        )));
    }

    // Compare full residency and expert offload against the same cache preference.
    // If the preference cannot be met, retain candidates at their ordinary cache minimum.
    let preference = super::memory::preferred_kv_tokens(
        options,
        capable.iter().any(|cap| cap.has_device_pool),
    );
    let mut feasible = Vec::new();
    let mut mem_rejections = Vec::new();
    let single = LoadOptions { max_concurrency: Some(1), ..options.clone() };
    for cand in capable {
        let mut rejection = None;
        for (reduced, trial) in [(false, options), (true, &single)] {
            if reduced && (options.max_concurrency.is_some() || cand.max_active <= 1) {
                break;
            }
            let misses_target = preference.is_some() && check(cand, trial, preference)?.is_some();
            if misses_target || preference.is_none() {
                if let Some(reason) = check(cand, trial, None)? {
                    rejection = Some(reason);
                    continue;
                }
            }
            feasible.push((reduced, misses_target, cand));
            rejection = None;
            break;
        }
        if let Some(reason) = rejection {
            mem_rejections.push(format!("{}: {reason}", cand.deployment_id));
        }
    }
    if feasible.is_empty() {
        let mut all_reasons = cap_rejections;
        all_reasons.extend(mem_rejections);
        return Err(invalid(format!(
            "no deployment fits the {target_label} and serving limits ({})",
            all_reasons.join("; ")
        )));
    }

    // Within the same cache and concurrency fit, prefer resident deployments before offloaded
    // deployments, then the widest feasible tensor-parallel size.
    feasible.sort_by_key(|&(reduced, misses_target, cap)| {
        (
            reduced,
            misses_target,
            cap.structural_rank(),
            std::cmp::Reverse(cap.tensor_parallel),
        )
    });
    let chosen = feasible[0].2;
    let mut summary = format!("{} ({})", chosen.deployment_id, chosen.mode_label());
    if !mem_rejections.is_empty() {
        summary.push_str(&format!("; skipped {}", mem_rejections.join(", ")));
    } else if !cap_rejections.is_empty() {
        summary.push_str(&format!("; filtered {}", cap_rejections.join(", ")));
    }
    Ok(SelectedDeployment {
        index: chosen.index,
        deployment_id: chosen.deployment_id.clone(),
        summary,
    })
}

/// Select one deployment from `candidates` using only structural capabilities, topology,
/// target device capabilities, and serving options.
pub fn select_deployment(
    candidates: &[DeploymentCapabilities],
    requested_tp: Option<u32>,
    requested_rank: Option<u32>,
    selection: &CapabilitySelection,
) -> Result<SelectedDeployment> {
    if candidates.is_empty() {
        return Err(invalid("core holds no prepared deployment"));
    }

    let allow_multi_tp =
        requested_tp.is_none() && requested_rank.is_none() && !selection.devices.is_empty();

    let matching: Vec<&DeploymentCapabilities> = candidates
        .iter()
        .filter(|c| {
            if let Some(tp) = requested_tp {
                c.tensor_parallel == tp
            } else if allow_multi_tp {
                let compatible_count = selection
                    .devices
                    .iter()
                    .filter(|d| d.architecture == c.architecture)
                    .count();
                if compatible_count > 0 {
                    c.tensor_parallel as usize <= compatible_count
                } else {
                    c.tensor_parallel as usize <= selection.devices.len()
                }
            } else {
                true
            }
        })
        .filter(|c| {
            requested_rank.is_none_or(|rank| c.ranks.iter().any(|r| r.rank == rank))
        })
        .collect();

    if matching.is_empty() {
        let available: Vec<u32> = candidates.iter().map(|c| c.tensor_parallel).collect();
        return Err(invalid(match requested_tp {
            Some(tp) => format!(
                "core has no tensor-parallel size {tp} deployment (available: {available:?})"
            ),
            None => format!(
                "core has no matching deployment for {} GPU(s) (available TP sizes: {available:?})",
                selection.devices.len()
            ),
        }));
    }

    let host_ram = selection
        .host_ram
        .unwrap_or_else(|| super::memory::host_ram_bytes().unwrap_or_default());
    let target_arch = selection
        .devices
        .iter()
        .find(|d| matching.iter().any(|c| c.architecture == d.architecture))
        .or_else(|| selection.devices.first())
        .map(|d| d.architecture);
    select_from_matching(
        matching,
        target_arch,
        allow_multi_tp,
        &selection.options,
        "target GPU memory",
        |cand, trial, preferred_tokens| {
            let compatible_devices: Vec<DeviceCapability>;
            let devices = if allow_multi_tp {
                compatible_devices = selection
                    .devices
                    .iter()
                    .copied()
                    .filter(|d| d.architecture == cand.architecture)
                    .collect();
                if compatible_devices.is_empty() {
                    selection.devices.as_slice()
                } else {
                    compatible_devices.as_slice()
                }
            } else {
                selection.devices.as_slice()
            };
            match check_deployment_feasibility(
                cand,
                devices,
                host_ram,
                requested_rank,
                trial,
                preferred_tokens,
            )? {
                Feasibility::Feasible => Ok(None),
                Feasibility::Infeasible { reason, .. } => Ok(Some(reason)),
            }
        },
    )
}

/// Select one multi-host deployment across a cluster of per-rank hosts.
///
/// Each entry in `ranks` corresponds to one host running rank `r` (`0..world`) with its own GPU
/// and host RAM. A candidate deployment is feasible only when every rank that reported device
/// capabilities fits on its own host without sharing host RAM or unified DRAM across hosts.
pub fn select_cluster_deployment(
    candidates: &[DeploymentCapabilities],
    requested_tp: Option<u32>,
    ranks: &[RankCapability],
    options: &LoadOptions,
) -> Result<SelectedDeployment> {
    if candidates.is_empty() {
        return Err(invalid("core holds no prepared deployment"));
    }
    let world = u32::try_from(ranks.len())
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("cluster deployment selection requires at least one rank"))?;

    let matching: Vec<&DeploymentCapabilities> = candidates
        .iter()
        .filter(|c| c.cluster_world == Some(world))
        .filter(|c| requested_tp.is_none_or(|tp| c.tensor_parallel == tp))
        .filter(|c| (0..world).all(|rank| c.ranks.iter().any(|r| r.rank == rank)))
        .collect();

    if matching.is_empty() {
        let available: Vec<u32> = candidates.iter().map(|c| c.tensor_parallel).collect();
        return Err(invalid(format!(
            "core has no {world}-rank multi-host deployment (available TP sizes: {available:?})"
        )));
    }

    select_from_matching(
        matching,
        ranks.iter().find_map(|r| r.device.map(|d| d.architecture)),
        false,
        options,
        "cluster GPU memory",
        |cand, trial, preferred_tokens| {
            for (rank_idx, rank_cap) in ranks.iter().enumerate() {
                let Some(dev) = rank_cap.device else {
                    continue;
                };
                let host_ram = rank_cap.host_ram.unwrap_or_default();
                if let Feasibility::Infeasible { reason, .. } = check_deployment_feasibility(
                    cand,
                    std::slice::from_ref(&dev),
                    host_ram,
                    Some(rank_idx as u32),
                    trial,
                    preferred_tokens,
                )? {
                    return Ok(Some(reason));
                }
            }
            Ok(None)
        },
    )
}

/// Default `MemoryLimit::Reserve` helper exposed for tests and diagnostic formatting.
#[allow(dead_code)]
pub(crate) fn _memory_limit_marker(_: MemoryLimit) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::PoolMemoryLimit;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn qwen38_resident(index: usize) -> DeploymentCapabilities {
        DeploymentCapabilities {
            index,
            deployment_id: "gb202-tp1-fixed".into(),
            hardware_identity: "gb202".into(),
            architecture: [12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            has_device_pool: false,
            has_async_transfers: false,
            has_external_extents: false,
            has_mapped_host_weights: false,
            max_active: 16,
            speculative_widths: vec![1, 6],
            max_draft_tokens: 5,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            spec_draft_page_offset: 0,
            plain_draft_page_offset: 0,
            max_sequence_tokens: 262_144,
            page_tokens: 64,
            logical_page_tokens: 64,
            reserve_bytes: 2 * GIB,
            engram: EngramMemoryProfile::default(),
            input_window_bytes: 0,
            source_window_bytes: 0,
            has_codec_layout: false,
            has_gpu_codec_module: false,
            ranks: vec![RankMemoryProfile {
                rank: 0,
                fixed_device_bytes: 69 * GIB,
                fixed_mapped_host_bytes: 64 * MIB,
                uses_tma: false,
                device_pools: vec![],
                kv_planes: vec![KvPlaneBounds {
                    name: "kv".into(),
                    unit_bytes: 64 * 1024,
                    alignment: 2 * MIB,
                    maximum: 65536,
                    pin_in_device: false,
                    replicated: false,
                }],
                state_row_name: "state_pool".into(),
                state_row_unit_bytes: 4 * MIB,
                state_row_alignment: 2 * MIB,
                state_row_maximum: 256,
                codec_fields: vec![],
                async_channels: vec![],
                has_external_extents: false,
                engram: EngramRankBytes::default(),
            }],
        }
    }

    fn qwen38_pooled(index: usize) -> DeploymentCapabilities {
        DeploymentCapabilities {
            index,
            deployment_id: "gb202-tp1-pooled".into(),
            hardware_identity: "gb202".into(),
            architecture: [12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            has_device_pool: true,
            has_async_transfers: true,
            has_external_extents: true,
            has_mapped_host_weights: false,
            max_active: 16,
            speculative_widths: vec![1, 6],
            max_draft_tokens: 5,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            spec_draft_page_offset: 0,
            plain_draft_page_offset: 0,
            max_sequence_tokens: 262_144,
            page_tokens: 64,
            logical_page_tokens: 64,
            reserve_bytes: 2 * GIB,
            engram: EngramMemoryProfile::default(),
            input_window_bytes: 0,
            source_window_bytes: 0,
            has_codec_layout: false,
            has_gpu_codec_module: false,
            ranks: vec![RankMemoryProfile {
                rank: 0,
                fixed_device_bytes: 6 * GIB,
                fixed_mapped_host_bytes: 64 * MIB,
                uses_tma: false,
                device_pools: vec![DevicePoolBounds {
                    min_bytes: 338 * MIB,
                    max_bytes: 64 * GIB,
                    alignment: 2 * MIB,
                }],
                kv_planes: vec![KvPlaneBounds {
                    name: "kv".into(),
                    unit_bytes: 64 * 1024,
                    alignment: 2 * MIB,
                    maximum: 65536,
                    pin_in_device: false,
                    replicated: false,
                }],
                state_row_name: "state_pool".into(),
                state_row_unit_bytes: 4 * MIB,
                state_row_alignment: 2 * MIB,
                state_row_maximum: 256,
                codec_fields: vec![],
                async_channels: vec![(4096, 64 * GIB)],
                has_external_extents: true,
                engram: EngramRankBytes::default(),
            }],
        }
    }

    fn discrete_gpu(free_gib: u64, total_gib: u64) -> DeviceCapability {
        DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: free_gib * GIB,
                total: total_gib * GIB,
            },
            multi_processor_count: Some(188),
        }
    }

    fn ram(free: u64, total: u64) -> MemorySnapshot {
        MemorySnapshot { free, total }
    }

    #[test]
    fn automatic_deployment_can_fit_fewer_slots_while_explicit_capacity_is_required() {
        let mut cap = qwen38_pooled(0);
        cap.ranks[0].state_row_maximum = 5;
        let device = discrete_gpu(32, 32);
        let host = ram(100 * GIB, 128 * GIB);
        assert_eq!(
            cap.check_feasibility(&[device], host, None, &LoadOptions::default())
                .unwrap(),
            Feasibility::Feasible
        );
        let fixed = LoadOptions {
            max_concurrency: Some(8),
            ..Default::default()
        };
        assert!(matches!(
            cap.check_feasibility(&[device], host, None, &fixed)
                .unwrap(),
            Feasibility::Infeasible { .. }
        ));
    }

    #[test]
    fn full_residency_wins_when_it_leaves_enough_cache_for_the_selected_mode() {
        let mut resident = qwen38_resident(0);
        let mut pooled = qwen38_pooled(1);
        for cap in [&mut resident, &mut pooled] {
            cap.max_active = 8;
            cap.ranks[0].kv_planes[0].unit_bytes = 4 * MIB;
        }
        let candidates = [resident, pooled];
        let select = |free, options| {
            select_deployment(&candidates, Some(1), None, &CapabilitySelection {
                devices: vec![discrete_gpu(free, 96)],
                host_ram: Some(ram(96 * GIB, 128 * GIB)),
                options,
            }).unwrap().index
        };
        // At 78 GiB free, resident weights and the ordinary 64K cache minimum fit,
        // while 128K requires another 4 GiB. At 90 GiB the resident target fits.
        assert_eq!(select(90, LoadOptions::default()), 0);
        assert_eq!(select(78, LoadOptions::default()), 1);
        assert_eq!(select(78, LoadOptions {
            kv_cache_limit: "65536".parse().unwrap(),
            ..Default::default()
        }), 0);
    }

    #[test]
    fn preferred_cache_is_limited_to_each_deployments_prepared_extent() {
        let mut resident = qwen38_resident(0);
        let mut pooled = qwen38_pooled(1);
        for cap in [&mut resident, &mut pooled] {
            cap.max_active = 8;
        }
        let mut candidates = [resident, pooled];
        let select = |caps: &[DeploymentCapabilities], limit| {
            select_deployment(caps, Some(1), None, &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(96 * GIB, 128 * GIB)),
                options: LoadOptions { kv_cache_limit: limit, max_concurrency: Some(8), ..Default::default() },
            }).unwrap().index
        };
        // Eight active requests require 1024 pages of 64 tokens each.
        candidates[0].ranks[0].kv_planes[0].maximum = 1024;
        assert_eq!(select(&candidates, "memory".parse().unwrap()), 0);
        assert_eq!(select(&candidates, "262144".parse().unwrap()), 0);
        candidates[0].ranks[0].kv_planes[0].maximum = 1023;
        assert_eq!(select(&candidates, "memory".parse().unwrap()), 1);
    }

    #[test]
    fn a_one_slot_feasibility_retry_does_not_displace_a_full_width_deployment() {
        let mut resident = qwen38_resident(0);
        resident.ranks[0].state_row_maximum = 2;
        let selection = CapabilitySelection {
            devices: vec![discrete_gpu(94, 96)],
            host_ram: Some(ram(96 * GIB, 128 * GIB)),
            options: LoadOptions::default(),
        };
        let candidates = [resident, qwen38_pooled(1)];
        assert_eq!(select_deployment(&candidates, Some(1), None, &selection).unwrap().index, 1);
    }

    #[test]
    fn zero_flag_automatic_selects_resident_on_96g_and_pooled_on_32g() {
        // Put pooled first in catalog to verify selection never depends on catalog order.
        let candidates = vec![qwen38_pooled(0), qwen38_resident(1)];

        // 96 GiB GPU with zero flags -> automatically chooses fixed residency.
        let sel_96 = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_96.deployment_id, "gb202-tp1-fixed");

        // 32 GiB GPU with zero flags -> resident cannot fit, automatically chooses pooled/async.
        let sel_32 = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_32.deployment_id, "gb202-tp1-pooled");
        assert!(sel_32.summary.contains("skipped gb202-tp1-fixed"));

        // 32 GiB GPU with minimal host RAM (disk offload last resort) still selects pooled/async.
        let sel_32_low_ram = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(512 * MIB, 16 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_32_low_ram.deployment_id, "gb202-tp1-pooled");
    }

    #[test]
    fn explicit_memory_and_pool_limits_route_by_capability_and_enforce_minimum() {
        let candidates = vec![qwen38_resident(0), qwen38_pooled(1)];

        // --memory-limit 32G on 96 GiB GPU -> resident exceeds 32 GiB -> selects pooled/async.
        let sel_mem = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(32 * GIB)),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_mem.deployment_id, "gb202-tp1-pooled");

        // --pool-vram 22G on 96 GiB GPU -> requires DEVICE_POOL -> selects pooled/async.
        let sel_vram_pool = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(22 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_vram_pool.deployment_id, "gb202-tp1-pooled");

        // --pool-ram 32G on 96 GiB GPU -> requires AsyncTransfer -> selects pooled/async.
        let sel_ram_pool = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_ram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(32 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_ram_pool.deployment_id, "gb202-tp1-pooled");

        // --pool-vram 100M below Sizing.minimum (338 MiB) -> rejects clearly.
        let err = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("device pool requires"), "{err}");

        // --memory-limit 4G cannot fit even the pooled deployment's 6 GiB fixed weights -> rejects.
        let err_tiny = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(4 * GIB)),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_tiny.contains("gb202-tp1-fixed") && err_tiny.contains("gb202-tp1-pooled"), "{err_tiny}");
    }

    #[test]
    fn kv_cache_extend_host_check_counts_replicated_planes_once_across_local_ranks() {
        let mut cap = qwen38_resident(0);
        cap.deployment_id = "gb202-tp2-replicated".into();
        cap.tensor_parallel = 2;
        cap.page_tokens = 128;
        cap.logical_page_tokens = 128;
        cap.max_sequence_tokens = 1_048_576;
        cap.max_active = 4;
        cap.ranks[0].fixed_device_bytes = 20 * GIB;
        cap.ranks[0].fixed_mapped_host_bytes = 0;
        cap.ranks[0].state_row_unit_bytes = 256 * MIB;
        cap.ranks[0].state_row_alignment = 2 * MIB;
        cap.ranks[0].state_row_maximum = 64;
        cap.ranks[0].kv_planes = vec![KvPlaneBounds {
            name: "latent".into(),
            unit_bytes: 16 * MIB,
            alignment: 2 * MIB,
            maximum: 8192,
            pin_in_device: false,
            replicated: true,
        }];
        let mut peer = cap.ranks[0].clone();
        peer.rank = 1;
        cap.ranks.push(peer);
        let gpu = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: 30 * GIB,
                total: 32 * GIB,
            },
            multi_processor_count: Some(96),
        };
        // 64k tokens = 512 pages * 16 MiB = 8 GiB of latent KV per rank, more than either
        // rank's VRAM holds, so each rank spills the same bytes into host RAM.
        let options = LoadOptions {
            kv_cache_limit: KvCacheLimit::Memory,
            kv_cache_extend: KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
            max_concurrency: Some(4),
            ..LoadOptions::default()
        };
        let host = ram(3 * GIB, 8 * GIB);
        let host_rejected = |res: Feasibility| {
            matches!(
                res,
                Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    ref reason,
                } if reason.contains("combined VRAM + host RAM")
            )
        };
        // Two snapshot rows above the execution rows alias 512 MiB of each rank's spill, which
        // stays per rank; the rest of both ranks' identical bytes shares one host allocation.
        let execution_rows = cap
            .min_cache_requirement(&cap.ranks[0], false, &options, None)
            .unwrap()
            .execution_rows;
        for rank in &mut cap.ranks {
            rank.state_row_maximum = execution_rows + 2;
        }
        assert_eq!(
            cap.check_feasibility(&[gpu, gpu], host, None, &options).unwrap(),
            Feasibility::Feasible
        );
        // Snapshot rows that can alias every spilled page leave no host chunk to share.
        for rank in &mut cap.ranks {
            rank.state_row_maximum = 64;
        }
        let res = cap.check_feasibility(&[gpu, gpu], host, None, &options).unwrap();
        assert!(
            host_rejected(res.clone()),
            "expected snapshot-aliased host spill to stay per rank, got {res:?}"
        );
        // Rank-private planes need host RAM for every rank's spill.
        for rank in &mut cap.ranks {
            rank.state_row_maximum = execution_rows + 2;
            rank.kv_planes[0].replicated = false;
        }
        let res = cap.check_feasibility(&[gpu, gpu], host, None, &options).unwrap();
        assert!(
            host_rejected(res.clone()),
            "expected per-rank host spill to exceed host RAM, got {res:?}"
        );
    }

    #[test]
    fn from_bodies_marks_symmetric_replicated_latent_planes() {
        let unit_bytes = 64 * 1024u64;
        let deployment = |replicated: bool| pwire::DeploymentBody {
            deployment_id: "latent-tp2".into(),
            architecture: vec![12, 0],
            tensor_parallel: 2,
            contract: Some(rwire::ServingContract {
                max_sequence_tokens: 131_072,
                page_tokens: 64,
                max_active: Some(4),
                model_contract: Some(rwire::ModelContract {
                    cache: Some(rwire::CacheContract {
                        page_tokens: 64,
                        regions: vec![rwire::HistoryRegion {
                            kind: rwire::HistoryKind::PagedLatent as i32,
                            storage: Some(rwire::StateView {
                                buffer: "latent_cache".into(),
                                offset: 0,
                                stride: unit_bytes,
                                nbytes: unit_bytes,
                            }),
                            replicated,
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = |rank: u32| pwire::RankBody {
            rank,
            allocations: vec![pwire::Allocation {
                name: "latent".into(),
                nbytes: 0,
                alignment: 2 * MIB,
                address: Some(0x3000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: Some(rwire::Sizing {
                    capacity: rwire::Capacity::KvPages as i32,
                    unit_bytes,
                    minimum: 0,
                    maximum: 65_536,
                    pin_in_device: false,
                }),
                relocations: vec![],
            }],
            execution: Some(rwire::Execution {
                max_active: 4,
                buffers: vec![rwire::Buffer {
                    name: "latent_cache".into(),
                    dtype: "uint8".into(),
                    shape: vec![65_536, unit_bytes],
                    strides: vec![unit_bytes, 1],
                    nbytes: 65_536 * unit_bytes,
                    reference: Some(rwire::Reference {
                        allocation: "latent".into(),
                        offset: 0,
                    }),
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let planes = |replicated: bool| {
            DeploymentCapabilities::from_bodies(0, "gb202", &deployment(replicated), &[rank(0), rank(1)])
                .unwrap()
                .ranks
                .iter()
                .map(|r| r.kv_planes[0].replicated)
                .collect::<Vec<_>>()
        };
        assert_eq!(planes(true), vec![true, true]);
        assert_eq!(planes(false), vec![false, false]);
    }

    #[test]
    fn multi_rank_tp_intersects_feasibility_across_all_ranks() {
        let mut res_tp2 = qwen38_resident(0);
        res_tp2.deployment_id = "gb202-tp2-fixed".into();
        res_tp2.tensor_parallel = 2;
        let mut r1 = res_tp2.ranks[0].clone();
        r1.rank = 1;
        res_tp2.ranks[0].fixed_device_bytes = 36 * GIB;
        r1.fixed_device_bytes = 36 * GIB;
        res_tp2.ranks.push(r1);

        let mut pool_tp2 = qwen38_pooled(1);
        pool_tp2.deployment_id = "gb202-tp2-pooled".into();
        pool_tp2.tensor_parallel = 2;
        let mut p1 = pool_tp2.ranks[0].clone();
        p1.rank = 1;
        pool_tp2.ranks[0].fixed_device_bytes = 4 * GIB;
        p1.fixed_device_bytes = 4 * GIB;
        pool_tp2.ranks.push(p1);

        // GPU 0 has 96 GiB free, GPU 1 has only 24 GiB free -> TP2 fixed fails on rank 1,
        // so both ranks select TP2 pooled.
        let chosen = select_deployment(
            &[res_tp2, pool_tp2],
            Some(2),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96), discrete_gpu(24, 32)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb202-tp2-pooled");
    }

    #[test]
    fn integrated_gpu_aggregates_unified_dram_across_local_ranks() {
        let mut res = qwen38_resident(0);
        res.architecture = [12, 1];
        res.ranks[0].fixed_device_bytes = 110 * GIB;

        let mut pooled = qwen38_pooled(1);
        pooled.architecture = [12, 1];
        pooled.ranks[0].fixed_device_bytes = 12 * GIB;

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        // 110 GiB fixed + reserve + min KV > 112 GiB free unified DRAM -> falls back to pooled.
        let chosen = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb202-tp1-pooled");

        // Smaller 69 GiB fixed model fits in 128 GiB unified DRAM -> selects resident.
        res.ranks[0].fixed_device_bytes = 69 * GIB;
        let chosen_res = select_deployment(
            &[res, pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen_res.deployment_id, "gb202-tp1-fixed");
    }

    #[test]
    fn state_row_estimate_uses_contract_rows_and_validates_decode_and_draft_depth() {
        let mut res = qwen38_resident(0);
        res.max_active = 32;
        res.ranks[0].fixed_device_bytes = 75 * GIB;
        res.ranks[0].state_row_unit_bytes = 122_014_720;
        res.has_decode_graph = false;

        let mut pooled = qwen38_pooled(1);
        pooled.max_active = 32;
        pooled.has_decode_graph = false;

        // With state_rows_per_request = 1 (33 rows ~= 3.75 GiB, not 225 rows ~= 25.6 GiB),
        // 75 GiB fixed + 3.75 GiB state + min KV fits on 96 GiB GPU -> selects resident.
        let sel = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(5),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel.deployment_id, "gb202-tp1-fixed");

        // Requesting --mtp-draft-tokens 0 on MTP-only deployments rejects cleanly.
        let err = select_deployment(
            &[res.clone(), pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(0),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("non-speculative decode graphs"), "{err}");

        // Single-deployment MTP-only core also emits the --include-no-mtp hint.
        let single_err = select_deployment(
            &[res],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(0),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(single_err.contains("--include-no-mtp"), "{single_err}");
    }

    #[test]
    fn mapped_host_weight_deployment_ranks_after_pure_vram_and_checks_host_ram() {
        let pure_vram = qwen38_resident(0);
        let mut mapped_host = qwen38_resident(1);
        mapped_host.deployment_id = "gb202-tp1-mapped-host".into();
        mapped_host.has_mapped_host_weights = true;
        mapped_host.ranks[0].fixed_device_bytes = 20 * GIB;
        mapped_host.ranks[0].fixed_mapped_host_bytes = 250 * GIB;
        let pooled = qwen38_pooled(2);

        assert_eq!(pure_vram.mode_label(), "resident");
        assert_eq!(mapped_host.mode_label(), "resident + mapped host");
        assert_eq!(pooled.mode_label(), "pooled + async offload");

        // On 96 GiB VRAM + 512 GiB RAM, all three fit -> pure VRAM wins.
        let candidates = vec![pooled.clone(), mapped_host.clone(), pure_vram.clone()];
        let sel_vram = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(450 * GIB, 512 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_vram.deployment_id, "gb202-tp1-fixed");

        // On 32 GiB VRAM + 512 GiB RAM, pure VRAM fails -> mapped-host resident beats pooled.
        let sel_mapped = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(450 * GIB, 512 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_mapped.deployment_id, "gb202-tp1-mapped-host");

        // On 32 GiB VRAM + 128 GiB RAM, 250 GiB mapped host cannot fit -> falls back to pooled.
        let sel_pooled = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(110 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_pooled.deployment_id, "gb202-tp1-pooled");
        assert!(
            sel_pooled.summary.contains("fixed mapped host memory"),
            "{}",
            sel_pooled.summary
        );
    }

    #[test]
    fn from_bodies_detects_mapped_host_weights_only_for_weight_initializers() {
        let base_deployment = pwire::DeploymentBody {
            deployment_id: "dep-0".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            ..Default::default()
        };
        let weight_use = |role: pwire::PayloadRole| pwire::PayloadUse {
            slice: Some(pwire::PayloadSlice {
                payload_id: vec![1; 32],
                offset: 0,
                nbytes: 4096,
            }),
            role: role as i32,
        };
        let mapped_alloc = pwire::Allocation {
            name: "host_buf".into(),
            nbytes: 4096,
            alignment: 4096,
            address: Some(0x1000_0000),
            memory: rwire::Memory::MappedHost as i32,
            sizing: None,
            relocations: vec![],
        };

        // Uninitialized MappedHost mailbox does not set `has_mapped_host_weights`.
        let mailbox_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc.clone()],
            ..Default::default()
        };
        let mailbox_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[mailbox_rank])
                .unwrap();
        assert!(!mailbox_cap.has_mapped_host_weights);

        // InitialState in MappedHost does not set `has_mapped_host_weights`.
        let state_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc.clone()],
            initializers: vec![pwire::Initializer {
                allocation: "host_buf".into(),
                destination_offset: 0,
                source: Some(weight_use(pwire::PayloadRole::InitialState)),
            }],
            ..Default::default()
        };
        let state_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[state_rank])
                .unwrap();
        assert!(!state_cap.has_mapped_host_weights);

        // StridedInitializer with Weights targeting MappedHost sets `has_mapped_host_weights`.
        let strided_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(weight_use(pwire::PayloadRole::Weights)),
                record_stride: 4096,
                record_count: 1,
                fields: vec![pwire::StridedField {
                    allocation: "host_buf".into(),
                    destination_offset: 0,
                    destination_stride: 4096,
                    source_offset: 0,
                    nbytes: 4096,
                    inner_count: 0,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            ..Default::default()
        };
        let strided_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[strided_rank])
                .unwrap();
        assert!(strided_cap.has_mapped_host_weights);
    }

    #[test]
    fn serving_headroom_matches_memory_headroom_without_artificial_gib_floor() {
        let mut cap = qwen38_resident(0);
        cap.reserve_bytes = 0;
        assert_eq!(cap.serving_headroom_bytes(), HEADROOM_BYTES);

        cap.reserve_bytes = 512 * MIB;
        assert_eq!(cap.serving_headroom_bytes(), 512 * MIB + HEADROOM_BYTES);

        cap.reserve_bytes = 2 * GIB;
        assert_eq!(cap.serving_headroom_bytes(), 2 * GIB + HEADROOM_BYTES);
    }

    #[test]
    fn integrated_gpu_enforces_pool_vram_minimum_and_budgets_before_async_reserve() {
        let mut res = qwen38_resident(0);
        res.deployment_id = "gb10-tp1-fixed".into();
        res.hardware_identity = "gb10".into();
        res.architecture = [12, 1];
        res.ranks[0].fixed_device_bytes = 69 * GIB;

        let mut pooled = qwen38_pooled(1);
        pooled.deployment_id = "gb10-tp1-pooled".into();
        pooled.hardware_identity = "gb10".into();
        pooled.architecture = [12, 1];
        pooled.ranks[0].fixed_device_bytes = 12 * GIB;

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };

        // `--pool-vram 100M` below Sizing.minimum (338 MiB) must reject on integrated GPUs too.
        let err_bytes = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_bytes.contains("device pool requires"), "{err_bytes}");

        // `--pool-vram 0.001` (128 MiB of 128 GiB) below Sizing.minimum must also reject.
        let err_frac = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Fraction(0.001))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_frac.contains("device pool requires"), "{err_frac}");

        // `--memory-limit 40G --pool-ram 64G` on 128 GiB Spark: `limited_budget` must run before
        // `async_transfer_device_reserve_from_specs` so the host pool clamps within the 40 GiB
        // budget (matching `memory.rs`) instead of sizing against unbudgeted 112 GiB free RAM and
        // falsely rejecting the pooled deployment.
        let chosen = select_deployment(
            &[res, pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(40 * GIB)),
                    pool_ram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(64 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb10-tp1-pooled");
    }

    #[test]
    fn multi_host_rank_zero_local_check_and_cluster_negotiation_respect_per_host_budgets() {
        let make_tp2_cluster = |id: &str,
                                arch: [i32; 2],
                                fixed_gib: u64,
                                mapped_gib: u64,
                                pooled: bool| {
            let mut dep = if pooled {
                qwen38_pooled(1)
            } else {
                qwen38_resident(0)
            };
            dep.deployment_id = id.into();
            dep.architecture = arch;
            dep.tensor_parallel = 2;
            dep.cluster_world = Some(2);
            dep.has_mapped_host_weights = mapped_gib > 0;
            dep.ranks[0].fixed_device_bytes = fixed_gib * GIB;
            dep.ranks[0].fixed_mapped_host_bytes = mapped_gib * GIB;
            let mut r1 = dep.ranks[0].clone();
            r1.rank = 1;
            dep.ranks.push(r1);
            dep
        };

        // Local rank-0 check on a 1-GPU host with a multi-host TP2 core must evaluate rank 0 on
        // the single local GPU rather than demanding 2 local devices on one host.
        let res_disc = make_tp2_cluster("gb202-tp2-fixed", [12, 0], 45, 0, false);
        let mapped_disc = make_tp2_cluster("gb202-tp2-mapped", [12, 0], 20, 120, false);
        let pool_disc = make_tp2_cluster("gb202-tp2-pooled", [12, 0], 6, 0, true);
        let local_r0 = select_deployment(
            &[res_disc.clone(), pool_disc.clone()],
            Some(2),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(local_r0.deployment_id, "gb202-tp2-fixed");

        // Cluster-wide negotiation: rank 0 has 96 GiB, rank 1 has 32 GiB -> picks pooled.
        let cluster_disc = select_cluster_deployment(
            &[res_disc.clone(), pool_disc.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(94, 96)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(cluster_disc.deployment_id, "gb202-tp2-pooled");
        assert!(
            cluster_disc.summary.contains("rank 1"),
            "{}",
            cluster_disc.summary
        );

        // Per-host RAM independence: rank 0 has 512 GiB RAM, rank 1 has 64 GiB RAM ->
        // mapped-host resident needing 120 GiB per host fails on rank 1 -> picks pooled.
        let cluster_ram = select_cluster_deployment(
            &[mapped_disc, pool_disc.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(450 * GIB, 512 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(56 * GIB, 64 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(cluster_ram.deployment_id, "gb202-tp2-pooled");
        assert!(
            cluster_ram.summary.contains("rank 1")
                && cluster_ram.summary.contains("fixed mapped host memory"),
            "{}",
            cluster_ram.summary
        );

        // Two 128 GiB GB10 hosts each holding one rank of a 75 GiB/rank resident deployment:
        // each host has its own 128 GiB unified DRAM (must NOT sum to 150 GiB on one host).
        let res_spark = make_tp2_cluster("gb10-tp2-fixed", [12, 1], 75, 0, false);
        let pool_spark = make_tp2_cluster("gb10-tp2-pooled", [12, 1], 12, 0, true);
        let spark = |free_gib: u64| DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: free_gib * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        let spark_res = select_cluster_deployment(
            &[res_spark.clone(), pool_spark.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(spark_res.deployment_id, "gb10-tp2-fixed");

        // When rank 1 has only 60 GiB free unified DRAM, cluster falls back to pooled.
        let spark_pool = select_cluster_deployment(
            &[res_spark, pool_spark],
            Some(2),
            &[
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
                RankCapability {
                    device: Some(spark(60)),
                    host_ram: Some(ram(60 * GIB, 128 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(spark_pool.deployment_id, "gb10-tp2-pooled");
        assert!(spark_pool.summary.contains("rank 1"), "{}", spark_pool.summary);

        // When rank 1 cannot fit even the pooled deployment, reject with a rank-1 diagnostic.
        let err = select_cluster_deployment(
            &[res_disc, pool_disc],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(94, 96)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(4, 32)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("gb202-tp2-fixed")
                && err.contains("gb202-tp2-pooled")
                && err.contains("rank 1"),
            "{err}"
        );
    }

    #[test]
    fn feasibility_classifies_host_vs_device_scope_and_cluster_rejects_ambiguous_tp() {
        let mut mapped = qwen38_resident(0);
        mapped.has_mapped_host_weights = true;
        mapped.ranks[0].fixed_device_bytes = 20 * GIB;
        mapped.ranks[0].fixed_mapped_host_bytes = 250 * GIB;
        assert!(matches!(
            mapped
                .check_feasibility(
                    &[discrete_gpu(31, 32)],
                    ram(110 * GIB, 128 * GIB),
                    None,
                    &LoadOptions::default(),
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));

        let pooled = qwen38_pooled(1);
        assert!(matches!(
            pooled
                .check_feasibility(
                    &[discrete_gpu(31, 32)],
                    ram(200 * GIB, 256 * GIB),
                    None,
                    &LoadOptions {
                        pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                        ..Default::default()
                    },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        let mut spark_pooled = qwen38_pooled(2);
        spark_pooled.architecture = [12, 1];
        assert!(matches!(
            spark_pooled
                .check_feasibility(
                    &[spark_128g],
                    ram(112 * GIB, 128 * GIB),
                    None,
                    &LoadOptions {
                        pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                        ..Default::default()
                    },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));

        let mut tp2_a = qwen38_resident(0);
        tp2_a.deployment_id = "gb202-tp2".into();
        tp2_a.tensor_parallel = 2;
        tp2_a.cluster_world = Some(2);
        let mut r1 = tp2_a.ranks[0].clone();
        r1.rank = 1;
        tp2_a.ranks.push(r1);
        let mut tp4_b = tp2_a.clone();
        tp4_b.index = 1;
        tp4_b.deployment_id = "gb202-tp4".into();
        tp4_b.tensor_parallel = 4;
        let err = select_cluster_deployment(
            &[tp2_a, tp4_b],
            None,
            &[RankCapability::default(), RankCapability::default()],
            &LoadOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("multiple tensor-parallel sizes"), "{err}");
    }

    #[test]
    fn speculative_draft_page_offset_and_per_plane_alignment_match_memory_capacities() {
        use crate::model::contract::{
            CacheContract, FrontendContract, GraphContract, GraphOperation, InputIndexing,
            PageTableView, PreparedContract, ValueBinding, ValueSource,
        };
        use crate::runtime_core::{
            KvCacheLimit,
            format::{Allocation as CoreAllocation, Context as CoreContext, Core, Memory},
            memory::{PRE_CONTEXT_OVERHEAD_BYTES, capacities, page_ceiling},
        };

        // 32 KV planes x 64 KiB unit bytes each, 2 MiB granule alignment per plane.
        // Summing unit_bytes once before aligning would undercount by 2x-4x vs per-plane alignment.
        const PLANES: usize = 32;
        const UNIT_BYTES: u64 = 64 * 1024;
        const GRANULE: u64 = 2 * MIB;
        const STATE_UNIT: u64 = 4 * MIB;
        const ACTIVE: u64 = 16;
        const PAGE_TOKENS: u64 = 64;
        const CONTEXT: u64 = 131_072;
        const FIXED_DEVICE: u64 = 10 * GIB;

        let mut pb_allocs = vec![
            pwire::Allocation {
                name: "weights".into(),
                nbytes: FIXED_DEVICE,
                alignment: GRANULE,
                address: Some(0x1000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            },
            pwire::Allocation {
                name: "state_pool".into(),
                nbytes: 0,
                alignment: GRANULE,
                address: Some(0x2000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: Some(rwire::Sizing {
                    capacity: rwire::Capacity::StateRows as i32,
                    unit_bytes: STATE_UNIT,
                    minimum: 0,
                    maximum: 256,
                    pin_in_device: false,
                }),
                relocations: vec![],
            },
        ];
        let mut core_allocs = vec![CoreAllocation {
            name: "state_pool".into(),
            nbytes: 0,
            alignment: GRANULE as usize,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x2000_0000),
            memory: Memory::Device,
            sizing: Some(rwire::Sizing {
                capacity: 0,
                unit_bytes: STATE_UNIT,
                minimum: 0,
                maximum: 256,
                pin_in_device: false,
            }),
        }];
        for idx in 0..PLANES {
            let name = format!("kv_{idx:02}");
            pb_allocs.push(pwire::Allocation {
                name: name.clone(),
                nbytes: 0,
                alignment: GRANULE,
                address: Some(0x3000_0000 + (idx as u64) * 0x1000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: Some(rwire::Sizing {
                    capacity: rwire::Capacity::KvPages as i32,
                    unit_bytes: UNIT_BYTES,
                    minimum: 0,
                    maximum: 65_536,
                    pin_in_device: false,
                }),
                relocations: vec![],
            });
            core_allocs.push(CoreAllocation {
                name,
                nbytes: 0,
                alignment: GRANULE as usize,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x3000_0000 + (idx as u64) * 0x1000_0000),
                memory: Memory::Device,
                sizing: Some(rwire::Sizing {
                    capacity: 1,
                    unit_bytes: UNIT_BYTES,
                    minimum: 0,
                    maximum: 65_536,
                    pin_in_device: false,
                }),
            });
        }

        let deployment = pwire::DeploymentBody {
            deployment_id: "parity-spec".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(rwire::ServingContract {
                max_sequence_tokens: CONTEXT,
                page_tokens: PAGE_TOKENS,
                max_active: Some(ACTIVE),
                reserve_bytes: Some(0),
                speculative_widths: vec![1, 6],
                model_contract: Some(rwire::ModelContract {
                    version: 1,
                    cache: Some(rwire::CacheContract {
                        page_tokens: PAGE_TOKENS,
                        regions: vec![],
                        page_tables: vec![
                            rwire::PageTableView {
                                buffer: "plain_pt".into(),
                                page_offset: 0,
                            },
                            rwire::PageTableView {
                                buffer: "spec_pt".into(),
                                page_offset: 2,
                            },
                            rwire::PageTableView {
                                buffer: "unused_pt".into(),
                                page_offset: 99,
                            },
                        ],
                        codec_layout: None,
                    }),
                    graphs: vec![
                        rwire::GraphContract {
                            graph: "decode".into(),
                            kind: rwire::GraphOperation::Decode as i32,
                            state_rows_per_request: 1,
                            inputs: vec![rwire::ValueBinding {
                                buffer: "plain_pt".into(),
                                source: rwire::ValueSource::PageTable as i32,
                                indexing: rwire::InputIndexing::RequestRow as i32,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                        rwire::GraphContract {
                            graph: "spec".into(),
                            kind: rwire::GraphOperation::Speculative as i32,
                            state_rows_per_request: 1,
                            inputs: vec![rwire::ValueBinding {
                                buffer: "spec_pt".into(),
                                source: rwire::ValueSource::PageTable as i32,
                                indexing: rwire::InputIndexing::RequestRow as i32,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank_body = pwire::RankBody {
            rank: 0,
            allocations: pb_allocs,
            execution: Some(rwire::Execution {
                max_active: ACTIVE,
                graphs: vec![
                    rwire::ExecutionGraph {
                        name: "decode".into(),
                        kind: "decode".into(),
                        batch_capacity: ACTIVE,
                        token_capacity: 1,
                        ..Default::default()
                    },
                    rwire::ExecutionGraph {
                        name: "spec".into(),
                        kind: "speculative".into(),
                        batch_capacity: ACTIVE,
                        token_capacity: 6,
                        draft_tokens: Some(5),
                        draft_source: 1,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut sharded = deployment.clone();
        sharded.contract.as_mut().unwrap().model_contract.as_mut().unwrap()
            .cache.as_mut().unwrap().page_tokens = 2 * PAGE_TOKENS;
        let sharded_cap = DeploymentCapabilities::from_bodies(
            0, "gb202", &sharded, std::slice::from_ref(&rank_body),
        ).unwrap();
        let token_limit = LoadOptions {
            kv_cache_limit: (48 * PAGE_TOKENS).to_string().parse().unwrap(),
            ..Default::default()
        };
        assert!(sharded_cap.min_cache_requirement(&sharded_cap.ranks[0], false, &token_limit, None).is_err());
        let cap = DeploymentCapabilities::from_bodies(0, "gb202", &deployment, &[rank_body])
            .unwrap();
        assert_eq!(cap.spec_draft_page_offset, 2);
        assert_eq!(cap.plain_draft_page_offset, 0);
        assert_eq!(cap.ranks[0].kv_planes.len(), PLANES);

        let core = Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: CoreContext::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: core_allocs,
        };
        let make_contract = |speculating: bool| PreparedContract {
            version: 1,
            vocabulary: 32_000,
            input_vocabulary: 32_000,
            iteration_bounds: None,
            audio_input: Default::default(),
            vision: crate::model::VisionCapabilities::disabled(),
            cache: CacheContract {
                page_tokens: PAGE_TOKENS as usize,
                regions: vec![],
                page_tables: vec![
                    PageTableView {
                        buffer: "plain_pt".into(),
                        page_offset: 0,
                    },
                    PageTableView {
                        buffer: "spec_pt".into(),
                        page_offset: 2,
                    },
                    PageTableView {
                        buffer: "unused_pt".into(),
                        page_offset: 99,
                    },
                ],
                codec_layout: None,
            },
            graphs: vec![if speculating {
                GraphContract {
                    graph: "spec".into(),
                    kind: GraphOperation::Speculative,
                    inputs: vec![ValueBinding {
                        buffer: "spec_pt".into(),
                        source: ValueSource::PageTable,
                        indexing: InputIndexing::RequestRow,
                        value_offset: 0,
                        padding: 0,
                        tensor: String::new(),
                        parameter: String::new(),
                    }],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                }
            } else {
                GraphContract {
                    graph: "decode".into(),
                    kind: GraphOperation::Decode,
                    inputs: vec![ValueBinding {
                        buffer: "plain_pt".into(),
                        source: ValueSource::PageTable,
                        indexing: InputIndexing::RequestRow,
                        value_offset: 0,
                        padding: 0,
                        tensor: String::new(),
                        parameter: String::new(),
                    }],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                }
            }],
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: vec![],
                position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: None,
                speech: None,
            },
            core_parameters: vec![],
        };

        // Parity check across every KV limit mode and both speculative (draft_offset=2 -> 3x pages)
        // and non-speculative (draft_offset=0 -> 1x pages): exact feasibility boundary matches
        // `memory::capacities` to the single byte.
        for (mode, mtp_draft_tokens, expected_min_pages, expected_kv_bytes) in [
            // (2 + 1) * 16 = 48 pages -> per-plane 48 * 64 KiB = 3 MiB -> align_up(2 MiB) = 4 MiB -> 32 * 4 MiB = 128 MiB.
            (KvCacheLimit::Context, None, 48u64, 128 * MIB),
            (KvCacheLimit::Concurrency, None, 48u64, 128 * MIB),
            // Plain decode: (0 + 1) * 16 = 16 pages -> per-plane 1 MiB -> align_up(2 MiB) = 2 MiB -> 32 * 2 MiB = 64 MiB.
            (KvCacheLimit::Context, Some(0), 16u64, 64 * MIB),
            // Memory mode: 16 * ceil(8192 / 64) = 2048 pages -> per-plane 128 MiB -> 32 * 128 MiB = 4 GiB.
            (KvCacheLimit::Memory, None, 2048u64, 4 * GIB),
        ] {
            let options = LoadOptions {
                kv_cache_limit: mode,
                max_concurrency: Some(ACTIVE as usize),
                mtp_draft_tokens,
                ..Default::default()
            };
            let req = cap.min_cache_requirement(&cap.ranks[0], false, &options, None).unwrap();
            assert_eq!(req.minimum_pages, expected_min_pages, "mode={mode:?} mtp={mtp_draft_tokens:?}");
            assert_eq!(req.kv_bytes, expected_kv_bytes, "mode={mode:?} mtp={mtp_draft_tokens:?}");
            let exact_cache = req.total_bytes().unwrap();

            let contract = make_contract(mtp_draft_tokens != Some(0));
            let ceiling = page_ceiling(mode, false, CONTEXT, ACTIVE, &contract).unwrap();
            assert!(
                capacities(
                    std::slice::from_ref(&core),
                    &[exact_cache],
                    ACTIVE,
                    1,
                    PAGE_TOKENS,
                    ceiling,
                    |_, _| Some(0),
                )
                .is_ok(),
                "memory::capacities must succeed at exact minimum cache ({exact_cache} B)"
            );
            assert!(
                capacities(
                    std::slice::from_ref(&core),
                    &[exact_cache - 1],
                    ACTIVE,
                    1,
                    PAGE_TOKENS,
                    ceiling,
                    |_, _| Some(0),
                )
                .is_err(),
                "memory::capacities must fail 1 B below minimum cache"
            );

            let fixed_and_headroom =
                FIXED_DEVICE + PRE_CONTEXT_OVERHEAD_BYTES + cap.serving_headroom_bytes();
            let exact_free = fixed_and_headroom + exact_cache;
            let exact_dev = DeviceCapability {
                architecture: [12, 0],
                integrated: false,
                memory: MemorySnapshot {
                    free: exact_free,
                    total: 96 * GIB,
                },
                multi_processor_count: Some(188),
            };
            assert_eq!(
                cap.check_feasibility(&[exact_dev], ram(200 * GIB, 256 * GIB), None, &options)
                    .unwrap(),
                Feasibility::Feasible,
                "check_feasibility must pass at exact parity boundary"
            );
            let tight_dev = DeviceCapability {
                memory: MemorySnapshot {
                    free: exact_free - 1,
                    total: 96 * GIB,
                },
                ..exact_dev
            };
            assert!(
                matches!(
                    cap.check_feasibility(&[tight_dev], ram(200 * GIB, 256 * GIB), None, &options)
                        .unwrap(),
                    Feasibility::Infeasible {
                        scope: InfeasibilityScope::Device,
                        ..
                    }
                ),
                "check_feasibility must fail 1 B below parity boundary"
            );
        }

        // Virtual extent overflow (`maximum < minimum_pages` or `execution_rows > state_row_maximum`)
        // must fail feasibility rather than silently clamping `minimum_pages`.
        let mut tiny_extent = cap.clone();
        tiny_extent.ranks[0].kv_planes[0].maximum = 100;
        assert!(matches!(
            tiny_extent
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(200 * GIB, 256 * GIB),
                    None,
                    &LoadOptions { max_concurrency: Some(ACTIVE as usize), ..Default::default() },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));
        let mut tiny_state = cap;
        tiny_state.ranks[0].state_row_maximum = ACTIVE; // needs ACTIVE + 1 = 17 rows
        assert!(matches!(
            tiny_state
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(200 * GIB, 256 * GIB),
                    None,
                    &LoadOptions { max_concurrency: Some(ACTIVE as usize), ..Default::default() },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));
    }

    #[test]
    fn engram_host_and_unified_memory_feasibility_matches_model_plan() {
        let make_engram_deployment = |partitioned: bool, rows: u64| -> DeploymentCapabilities {
            // NVFP4 embedding width 512 -> 256 B/row weights, 32 B/row scales.
            let table = if partitioned {
                pwire::EngramTable {
                    layer: 1,
                    rows,
                    embedding_width: 512,
                    scale_block: 16,
                    encoding: pwire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    hash_buffer: "hash".into(),
                    prefetch_buffer: "prefetch".into(),
                    hash: Some(pwire::EngramHash {
                        method: pwire::engram_hash::Method::EosXorModulo as i32,
                        ..Default::default()
                    }),
                    shards: vec![
                        pwire::EngramTableShard {
                            rank: 0,
                            first_row: 0,
                            rows: rows / 2,
                            weights: None,
                            scales: None,
                        },
                        pwire::EngramTableShard {
                            rank: 1,
                            first_row: rows / 2,
                            rows: rows / 2,
                            weights: None,
                            scales: None,
                        },
                    ],
                    ..Default::default()
                }
            } else {
                pwire::EngramTable {
                    layer: 1,
                    rows,
                    embedding_width: 512,
                    scale_block: 16,
                    encoding: pwire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    hash_buffer: "hash".into(),
                    prefetch_buffer: "prefetch".into(),
                    hash: Some(pwire::EngramHash {
                        method: pwire::engram_hash::Method::EosXorModulo as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            };
            let deployment = pwire::DeploymentBody {
                deployment_id: "engram-dep".into(),
                architecture: vec![12, 1],
                tensor_parallel: 2,
                cluster: Some(rwire::Cluster {
                    world: 2,
                    export_id: "exp".into(),
                }),
                contract: Some(rwire::ServingContract {
                    max_sequence_tokens: 131_072,
                    page_tokens: 64,
                    max_active: Some(16),
                    reserve_bytes: Some(2 * GIB),
                    ..Default::default()
                }),
                engram: Some(pwire::Engram {
                    compressed_vocabulary: 1024,
                    pad_token_id: 0,
                    token_map: vec![],
                    tables: vec![table],
                }),
                ..Default::default()
            };
            let make_rank = |rank: u32| pwire::RankBody {
                rank,
                allocations: vec![
                    pwire::Allocation {
                        name: "weights".into(),
                        nbytes: 20 * GIB,
                        alignment: 2 * MIB,
                        address: Some(0x1000_0000),
                        memory: rwire::Memory::Device as i32,
                        sizing: None,
                        relocations: vec![],
                    },
                    pwire::Allocation {
                        name: "state_pool".into(),
                        nbytes: 0,
                        alignment: 2 * MIB,
                        address: Some(0x2000_0000),
                        memory: rwire::Memory::Device as i32,
                        sizing: Some(rwire::Sizing {
                            capacity: rwire::Capacity::StateRows as i32,
                            unit_bytes: 4 * MIB,
                            minimum: 0,
                            maximum: 256,
                            pin_in_device: false,
                        }),
                        relocations: vec![],
                    },
                    pwire::Allocation {
                        name: "kv".into(),
                        nbytes: 0,
                        alignment: 2 * MIB,
                        address: Some(0x3000_0000),
                        memory: rwire::Memory::Device as i32,
                        sizing: Some(rwire::Sizing {
                            capacity: rwire::Capacity::KvPages as i32,
                            unit_bytes: 64 * 1024,
                            minimum: 0,
                            maximum: 65_536,
                            pin_in_device: false,
                        }),
                        relocations: vec![],
                    },
                ],
                execution: Some(rwire::Execution {
                    max_active: 16,
                    buffers: vec![
                        rwire::Buffer {
                            name: "hash".into(),
                            dtype: "int64".into(),
                            shape: vec![512, 16],
                            strides: vec![16, 1],
                            nbytes: 512 * 16 * 8,
                            reference: None,
                        },
                        rwire::Buffer {
                            name: "prefetch".into(),
                            dtype: "int64".into(),
                            shape: vec![1026],
                            strides: vec![1],
                            nbytes: 1026 * 8,
                            reference: None,
                        },
                    ],
                    graphs: vec![rwire::ExecutionGraph {
                        name: "prefill".into(),
                        kind: "prefill".into(),
                        batch_capacity: 1,
                        token_capacity: 512,
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            };
            DeploymentCapabilities::from_bodies(
                0,
                "gb10",
                &deployment,
                &[make_rank(0), make_rank(1)],
            )
            .unwrap()
        };

        // 400M rows * 256 B = ~95.37 GiB weights, 400M * 32 B = ~11.92 GiB scales (~107.29 GiB total).
        let unpart = make_engram_deployment(false, 400_000_000);
        assert!(unpart.engram.has_tables && unpart.engram.has_scale_planes);
        assert_eq!(unpart.ranks[0].engram.weight_bytes, 0);
        assert_eq!(unpart.engram.shared_weight_bytes, 400_000_000u64 * 256);
        assert_eq!(unpart.engram.shared_scale_bytes, 400_000_000u64 * 32);

        // Single-host TP2 unpartitioned deduplicates the shared table once per host.
        let mut unpart_single_host = unpart.clone();
        unpart_single_host.cluster_world = None;
        let ram_opts = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        let host_ram_need = unpart_single_host
            .engram_host_bytes(None, false, &ram_opts)
            .unwrap();
        assert_eq!(
            host_ram_need,
            unpart.engram.shared_weight_bytes
                + unpart.engram.shared_scale_bytes
                + unpart.engram.shared_staging_bytes
        );

        // Partitioned TP2 splits weights/scales across rank 0 and rank 1 (~53.6 GiB per rank).
        let part = make_engram_deployment(true, 400_000_000);
        assert_eq!(part.engram.shared_weight_bytes, 0);
        assert_eq!(part.ranks[0].engram.weight_bytes, 200_000_000u64 * 256);
        assert_eq!(part.ranks[1].engram.weight_bytes, 200_000_000u64 * 256);

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        // On 128 GiB DGX Spark (unified DRAM):
        // - Unpartitioned 107 GiB Engram in RAM + 20 GiB weights > 112 GiB free -> infeasible.
        assert!(matches!(
            unpart
                .check_feasibility(&[spark_128g], ram(112 * GIB, 128 * GIB), Some(0), &ram_opts)
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));
        // - Unpartitioned on Disk (integrated default: 1 GiB row cache, no resident scales) -> feasible.
        assert_eq!(
            unpart
                .check_feasibility(
                    &[spark_128g],
                    ram(112 * GIB, 128 * GIB),
                    Some(0),
                    &LoadOptions::default(),
                )
                .unwrap(),
            Feasibility::Feasible
        );
        // - Partitioned 53.6 GiB/rank Engram in RAM + 20 GiB weights fits on a 128 GiB Spark rank.
        assert_eq!(
            part.check_feasibility(&[spark_128g], ram(112 * GIB, 128 * GIB), Some(0), &ram_opts)
                .unwrap(),
            Feasibility::Feasible
        );

        // Discrete GPU host-RAM check for multi-hundred-GiB Engram tables (e.g., 524.80 GiB).
        let mut discrete_engram = make_engram_deployment(false, 2_000_000_000); // ~536 GiB weights+scales
        discrete_engram.architecture = [12, 0];
        discrete_engram.cluster_world = None;
        discrete_engram.tensor_parallel = 1;
        discrete_engram.ranks.truncate(1);
        assert!(matches!(
            discrete_engram
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(256 * GIB, 256 * GIB),
                    None,
                    &ram_opts,
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));
        assert_eq!(
            discrete_engram
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(640 * GIB, 768 * GIB),
                    None,
                    &ram_opts,
                )
                .unwrap(),
            Feasibility::Feasible
        );
        // Explicit discrete disk mode keeps scales (~59.6 GiB) + 4 GiB row cache in host RAM -> fails on 32 GiB RAM, passes on 128 GiB RAM.
        let disk_opts = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Disk),
            ..Default::default()
        };
        assert!(matches!(
            discrete_engram
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(32 * GIB, 32 * GIB),
                    None,
                    &disk_opts,
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));
        assert_eq!(
            discrete_engram
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(128 * GIB, 128 * GIB),
                    None,
                    &disk_opts,
                )
                .unwrap(),
            Feasibility::Feasible
        );
        // Automatic embedding storage (`LoadOptions::default()`) gracefully degrades on 32 GiB RAM.
        assert_eq!(
            discrete_engram
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(32 * GIB, 32 * GIB),
                    None,
                    &LoadOptions::default(),
                )
                .unwrap(),
            Feasibility::Feasible
        );

        // Capability check rejects Engram options on deployments without tables.
        let no_engram = qwen38_resident(0);
        assert!(
            no_engram
                .check_requested_capabilities(&LoadOptions {
                    embedding_table_cache_bytes: Some(GIB),
                    ..Default::default()
                })
                .is_err()
        );
        assert!(
            no_engram
                .check_requested_capabilities(&LoadOptions {
                    embedding_table_resident_scales: Some(true),
                    ..Default::default()
                })
                .is_err()
        );
    }

    #[test]
    fn prefix_cache_offload_feasibility_on_integrated_and_discrete() {
        let mut res = qwen38_resident(0);
        res.architecture = [12, 1];
        res.ranks[0].fixed_device_bytes = 69 * GIB;

        let mut pooled = qwen38_pooled(1);
        pooled.architecture = [12, 1];
        pooled.ranks[0].fixed_device_bytes = 12 * GIB;

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        // Without --prefix-cache-memory, 69 GiB resident fits on 128 GiB DGX Spark.
        let sel_plain = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_plain.deployment_id, "gb202-tp1-fixed");

        // With --prefix-cache-memory 48G on 128 GiB DGX Spark, 69 GiB resident + 48 GiB warm
        // prefix cache exceeds unified DRAM -> automatically selects pooled (12 GiB + 48 GiB fits).
        let offload_48g = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(48 * GIB),
                ..Default::default()
            },
            ..Default::default()
        };
        let sel_offload = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: offload_48g.clone(),
            },
        )
        .unwrap();
        assert_eq!(sel_offload.deployment_id, "gb202-tp1-pooled");
        assert!(sel_offload.summary.contains("skipped gb202-tp1-fixed"), "{}", sel_offload.summary);

        // On a discrete GPU, --prefix-cache-memory 96G checks host RAM and GPU page-table overhead.
        let disc_res = qwen38_resident(0);
        let offload_96g = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(96 * GIB),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            disc_res
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(64 * GIB, 64 * GIB),
                    None,
                    &offload_96g,
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));
        assert_eq!(
            disc_res
                .check_feasibility(
                    &[discrete_gpu(94, 96)],
                    ram(200 * GIB, 256 * GIB),
                    None,
                    &offload_96g,
                )
                .unwrap(),
            Feasibility::Feasible
        );

        // Lossless checkpoint compression requires codec layout (and embedded GPU module for gpu mode).
        let cpu_compress = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(GIB),
                compression: crate::offload::KvCompression::Cpu,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(disc_res.check_requested_capabilities(&cpu_compress).is_err());
        let mut with_codec = disc_res;
        with_codec.has_codec_layout = true;
        assert!(with_codec.check_requested_capabilities(&cpu_compress).is_ok());
        let gpu_compress = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(GIB),
                compression: crate::offload::KvCompression::Gpu,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(with_codec.check_requested_capabilities(&gpu_compress).is_err());
        with_codec.has_gpu_codec_module = true;
        assert!(with_codec.check_requested_capabilities(&gpu_compress).is_ok());

        // `--lossless-kv-compression` without any offload tier surfaces `validate_compression()`'s
        // diagnostic instead of failing inside `checked_profile(&[])` with "no cache ranks".
        let compress_no_tier = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                compression: crate::offload::KvCompression::Cpu,
                ..Default::default()
            },
            ..Default::default()
        };
        let cap_err = with_codec
            .check_requested_capabilities(&compress_no_tier)
            .unwrap_err();
        assert!(
            cap_err.contains("requires an offload tier") && !cap_err.contains("no cache ranks"),
            "{cap_err}"
        );
        let feas_err = with_codec
            .check_feasibility(
                &[discrete_gpu(94, 96)],
                ram(200 * GIB, 256 * GIB),
                None,
                &compress_no_tier,
            )
            .unwrap_err()
            .to_string();
        assert!(
            feas_err.contains("requires an offload tier") && !feas_err.contains("no cache ranks"),
            "{feas_err}"
        );
        let mut with_codec_alt = with_codec.clone();
        with_codec_alt.index = 1;
        with_codec_alt.deployment_id = "gb202-tp1-alt".into();
        let select_err = select_deployment(
            &[with_codec, with_codec_alt],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: compress_no_tier,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            select_err.contains("requires an offload tier")
                && !select_err.contains("no cache ranks"),
            "{select_err}"
        );
    }

    #[test]
    fn sm120_tma_pre_context_reserve_applies_only_to_sm120_tma_ranks() {
        use crate::runtime_core::memory::{PRE_CONTEXT_OVERHEAD_BYTES, SM120_TMA_RESERVE_BYTES};

        // `from_bodies` detects TMA from TensorMap relocations and >=128 B by-value params,
        // without false-positiving on kernel symbols containing "tma" as a substring.
        let dep = pwire::DeploymentBody {
            deployment_id: "sm120-tma".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            ..Default::default()
        };
        let plain_rank = pwire::RankBody {
            rank: 0,
            functions: vec![
                pwire::Function {
                    module: "m".into(),
                    symbol: "gemm_plain".into(),
                    parameter_sizes: vec![8, 8, 4],
                    attributes: vec![],
                },
                pwire::Function {
                    module: "m".into(),
                    symbol: "OnlineSoftmaxKernel".into(),
                    parameter_sizes: vec![8, 8, 4],
                    attributes: vec![],
                },
                pwire::Function {
                    module: "m".into(),
                    symbol: "apply_bitmask".into(),
                    parameter_sizes: vec![8, 8, 4],
                    attributes: vec![],
                },
            ],
            ..Default::default()
        };
        assert!(
            !DeploymentCapabilities::from_bodies(0, "gb202", &dep, &[plain_rank])
                .unwrap()
                .ranks[0]
                .uses_tma
        );
        let tma_param_rank = pwire::RankBody {
            rank: 0,
            functions: vec![pwire::Function {
                module: "m".into(),
                symbol: "b12x_kernel".into(),
                parameter_sizes: vec![8, 128, 8],
                attributes: vec![],
            }],
            ..Default::default()
        };
        assert!(
            DeploymentCapabilities::from_bodies(0, "gb202", &dep, &[tma_param_rank])
                .unwrap()
                .ranks[0]
                .uses_tma
        );
        let tma_reloc_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![pwire::Allocation {
                name: "desc".into(),
                nbytes: 128,
                alignment: 64,
                address: Some(0x1000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![rwire::Relocation {
                    offset: 0,
                    target: Some(rwire::Reference {
                        allocation: "desc".into(),
                        offset: 0,
                    }),
                    kind: rwire::RelocationKind::TensorMap as i32,
                }],
            }],
            ..Default::default()
        };
        assert!(
            DeploymentCapabilities::from_bodies(0, "gb202", &dep, &[tma_reloc_rank])
                .unwrap()
                .ranks[0]
                .uses_tma
        );

        // Construct a resident candidate whose free memory leaves 2 GiB above non-TMA minimums:
        // fits without TMA reserve (512 MiB), fails on SM120 with TMA reserve (+3688 MiB -> routes
        // to pooled), and still fits on SM103 even with `uses_tma = true`.
        let mut res_tma = qwen38_resident(0);
        res_tma.ranks[0].uses_tma = true;
        let mut pooled_tma = qwen38_pooled(1);
        pooled_tma.ranks[0].uses_tma = true;

        let mut res_no_tma = res_tma.clone();
        res_no_tma.ranks[0].uses_tma = false;
        let base_need = res_no_tma
            .min_rank_device_bytes(
                &res_no_tma.ranks[0],
                &LoadOptions::default(),
                false,
                1,
                res_no_tma.ranks[0].fixed_mapped_host_bytes,
                ram(200 * GIB, 256 * GIB),
            )
            .unwrap()
            + res_no_tma.serving_headroom_bytes();
        let tma_need = res_tma
            .min_rank_device_bytes(
                &res_tma.ranks[0],
                &LoadOptions::default(),
                false,
                1,
                res_tma.ranks[0].fixed_mapped_host_bytes,
                ram(200 * GIB, 256 * GIB),
            )
            .unwrap()
            + res_tma.serving_headroom_bytes();
        assert_eq!(tma_need - base_need, SM120_TMA_RESERVE_BYTES);
        assert!(PRE_CONTEXT_OVERHEAD_BYTES < SM120_TMA_RESERVE_BYTES);

        let tight_sm120 = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: base_need + 2 * GIB,
                total: 96 * GIB,
            },
            multi_processor_count: Some(188),
        };
        // Non-TMA SM120 fits resident; TMA SM120 routes to pooled.
        assert_eq!(
            res_no_tma
                .check_feasibility(&[tight_sm120], ram(200 * GIB, 256 * GIB), None, &LoadOptions::default())
                .unwrap(),
            Feasibility::Feasible
        );
        let chosen = select_deployment(
            &[res_tma.clone(), pooled_tma],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![tight_sm120],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb202-tp1-pooled");

        // On SM103, `uses_tma = true` does not charge SM120's ~3.60 GiB TMA tile reserve.
        let mut res_sm103 = res_tma;
        res_sm103.architecture = [10, 3];
        let tight_sm103 = DeviceCapability {
            architecture: [10, 3],
            ..tight_sm120
        };
        assert_eq!(
            res_sm103
                .check_feasibility(&[tight_sm103], ram(200 * GIB, 256 * GIB), None, &LoadOptions::default())
                .unwrap(),
            Feasibility::Feasible
        );
    }

    #[test]
    fn from_bodies_rejects_duplicate_state_rows_and_ignores_unknown_codec_revision() {
        let dep = pwire::DeploymentBody {
            deployment_id: "sm120-malformed".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            ..Default::default()
        };
        let state_alloc = |name: &str| pwire::Allocation {
            name: name.into(),
            nbytes: 0,
            alignment: 2 * MIB,
            address: Some(0x1000_0000),
            memory: rwire::Memory::Device as i32,
            sizing: Some(rwire::Sizing {
                capacity: rwire::Capacity::StateRows as i32,
                unit_bytes: 4 * MIB,
                minimum: 1,
                maximum: 64,
                pin_in_device: false,
            }),
            relocations: vec![],
        };
        let dup_state_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![state_alloc("state_a"), state_alloc("state_b")],
            ..Default::default()
        };
        let err = DeploymentCapabilities::from_bodies(0, "gb202", &dep, &[dup_state_rank])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("more than one continuation-row allocation"),
            "{err}"
        );

        let rev2_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![state_alloc("state_pool")],
            execution: Some(rwire::Execution {
                buffers: vec![rwire::Buffer {
                    name: "state_view".into(),
                    nbytes: 4 * MIB,
                    reference: Some(rwire::Reference {
                        allocation: "state_pool".into(),
                        offset: 0,
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let layout_v1 = rwire::CodecLayout {
            revision: 1,
            fields: vec![rwire::CodecField {
                buffer: "state_view".into(),
                offset: 0,
                length: 64,
                encoding: 1,
            }],
            ..Default::default()
        };
        assert_eq!(rank_codec_fields(&rev2_rank, &layout_v1).unwrap().len(), 1);
        let mut layout_v2 = layout_v1;
        layout_v2.revision = 2;
        assert!(rank_codec_fields(&rev2_rank, &layout_v2).is_none());
    }

    #[test]
    fn kv_cache_extend_tokens_validates_integrated_unified_memory_and_discrete_state_rows() {
        let mut cap = qwen38_resident(0);
        cap.deployment_id = "sm121-unified".into();
        cap.architecture = [12, 1];
        cap.page_tokens = 128;
        cap.logical_page_tokens = 128;
        cap.max_sequence_tokens = 1_048_576;
        cap.max_active = 4;
        cap.ranks[0].fixed_device_bytes = 20 * GIB;
        cap.ranks[0].fixed_mapped_host_bytes = 0;
        cap.ranks[0].state_row_unit_bytes = 256 * MIB;
        cap.ranks[0].state_row_alignment = 2 * MIB;
        cap.ranks[0].state_row_maximum = 64;
        cap.ranks[0].kv_planes = vec![KvPlaneBounds {
            name: "kv".into(),
            unit_bytes: 16 * MIB,
            alignment: 2 * MIB,
            maximum: 8192,
            pin_in_device: false,
            replicated: false,
        }];
        let unified_dev = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 40 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        let host = ram(40 * GIB, 128 * GIB);

        // 512k tokens = 4096 pages * 16 MiB = 64 GiB KV > ~14 GiB remaining unified RAM.
        let over_opts = LoadOptions {
            kv_cache_limit: KvCacheLimit::Memory,
            kv_cache_extend: KvCacheExtend::Tokens(NonZeroU64::new(524_288).unwrap()),
            ..LoadOptions::default()
        };
        let res = cap
            .check_feasibility(&[unified_dev], host, None, &over_opts)
            .unwrap();
        assert!(
            matches!(
                res,
                Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    ref reason,
                } if reason.contains("available unified memory")
            ),
            "expected integrated --kv-cache-extend infeasibility, got {res:?}"
        );

        // 64k tokens = 512 pages * 16 MiB = 8 GiB KV fits inside ~14 GiB remaining unified RAM.
        let fit_opts = LoadOptions {
            kv_cache_limit: KvCacheLimit::Memory,
            kv_cache_extend: KvCacheExtend::Tokens(NonZeroU64::new(65_536).unwrap()),
            max_concurrency: Some(4),
            ..LoadOptions::default()
        };
        assert_eq!(
            cap.check_feasibility(&[unified_dev], host, None, &fit_opts)
                .unwrap(),
            Feasibility::Feasible
        );

        // Discrete GPU must subtract execution state_bytes from max_vram_for_kv.
        let mut discrete_cap = cap;
        discrete_cap.architecture = [12, 0];
        discrete_cap.ranks[0].fixed_device_bytes = 20 * GIB;
        // 5 execution rows * 256 MiB = 1.25 GiB state_bytes.
        let discrete_dev = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: 30 * GIB,
                total: 32 * GIB,
            },
            multi_processor_count: Some(96),
        };
        let tight_host = ram(1 * GIB, 8 * GIB);
        // Combined VRAM after fixed+headroom (~7.25 GiB) minus 1.25 GiB state_bytes + 1 GiB host
        // is ~7.0 GiB < 8 GiB (64k tokens), whereas ignoring state_bytes would leave ~8.25 GiB.
        let tight_res = discrete_cap
            .check_feasibility(&[discrete_dev], tight_host, None, &fit_opts)
            .unwrap();
        assert!(
            matches!(
                tight_res,
                Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    ref reason,
                } if reason.contains("combined VRAM + host RAM")
            ),
            "expected discrete --kv-cache-extend infeasibility, got {tight_res:?}"
        );
        // Adding 1 GiB more host RAM crosses 8 GiB combined and becomes feasible.
        assert_eq!(
            discrete_cap
                .check_feasibility(&[discrete_dev], ram(2 * GIB, 8 * GIB), None, &fit_opts)
                .unwrap(),
            Feasibility::Feasible
        );

        // Sequence-parallel sharding (physical=64, logical=128): 512k tokens needs 4096 logical
        // pages (not 8192 physical pages) and matches --kv-cache-limit 524288 without contradiction.
        let mut sp_cap = discrete_cap;
        sp_cap.page_tokens = 64;
        sp_cap.logical_page_tokens = 128;
        sp_cap.ranks[0].kv_planes = vec![KvPlaneBounds {
            name: "kv".into(),
            unit_bytes: 2 * MIB,
            alignment: 2 * MIB,
            maximum: 4096,
            pin_in_device: false,
            replicated: false,
        }];
        let sp_opts = LoadOptions {
            kv_cache_limit: KvCacheLimit::Tokens(NonZeroU64::new(524_288).unwrap()),
            kv_cache_extend: KvCacheExtend::Tokens(NonZeroU64::new(524_288).unwrap()),
            max_concurrency: Some(4),
            ..LoadOptions::default()
        };
        // 4096 pages * 2 MiB = 8 GiB fits inside 6 GiB VRAM + 2 GiB host RAM and <= 4096 virtual pages.
        assert_eq!(
            sp_cap
                .check_feasibility(&[discrete_dev], ram(2 * GIB, 8 * GIB), None, &sp_opts)
                .unwrap(),
            Feasibility::Feasible
        );
    }

    #[test]
    fn from_bodies_counts_diffusion_state_rows_under_speculation_when_speculation_disabled() {
        let dep = pwire::DeploymentBody {
            deployment_id: "sm120-spec-omni".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(rwire::ServingContract {
                max_active: Some(2),
                speculative_widths: vec![1, 4],
                speculative_token_capacity: 8,
                model_contract: Some(rwire::ModelContract {
                    graphs: vec![
                        rwire::GraphContract {
                            graph: "spec_b1_w4".into(),
                            kind: rwire::GraphOperation::Speculative as i32,
                            state_rows_per_request: 2,
                            ..Default::default()
                        },
                        rwire::GraphContract {
                            graph: "diffusion_denoise_b1".into(),
                            kind: rwire::GraphOperation::DiffusionDenoise as i32,
                            state_rows_per_request: 4,
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = pwire::RankBody {
            rank: 0,
            execution: Some(rwire::Execution {
                max_active: 2,
                graphs: vec![
                    rwire::ExecutionGraph {
                        name: "spec_b1_w4".into(),
                        kind: "speculative".into(),
                        batch_capacity: 1,
                        token_capacity: 4,
                        draft_tokens: Some(3),
                        verify_tokens: Some(4),
                        draft_source: 1,
                        speculation_enabled: Some(true),
                        ..Default::default()
                    },
                    rwire::ExecutionGraph {
                        name: "diffusion_denoise_b1".into(),
                        kind: "diffusion_denoise".into(),
                        batch_capacity: 1,
                        token_capacity: 256,
                        speculation_enabled: Some(false),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let cap = DeploymentCapabilities::from_bodies(0, "gb202", &dep, &[rank]).unwrap();
        assert_eq!(cap.spec_state_rows_per_request, 4);
        assert_eq!(cap.plain_state_rows_per_request, 4);
    }

    #[test]
    fn extract_engram_profile_scales_staging_and_prefetch_for_unpartitioned_per_rank_tables() {
        let make_rank = |rank: u32, heads: u64| pwire::RankBody {
            rank,
            execution: Some(rwire::Execution {
                buffers: vec![
                    rwire::Buffer {
                        name: "engram_hashes".into(),
                        dtype: "int64".into(),
                        shape: vec![128, heads],
                        strides: vec![heads, 1],
                        nbytes: 128 * heads * 8,
                        ..Default::default()
                    },
                    rwire::Buffer {
                        name: "engram_prefetch".into(),
                        dtype: "int64".into(),
                        shape: vec![770],
                        strides: vec![1],
                        nbytes: 770 * 8,
                        ..Default::default()
                    },
                ],
                graphs: vec![rwire::ExecutionGraph {
                    name: "prefill".into(),
                    kind: "prefill".into(),
                    batch_capacity: 1,
                    token_capacity: 128,
                    packed_token_capacity: 128,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let make_profile = |rank: u32| RankMemoryProfile {
            rank,
            fixed_device_bytes: 0,
            fixed_mapped_host_bytes: 0,
            uses_tma: false,
            device_pools: vec![],
            kv_planes: vec![],
            state_row_name: String::new(),
            state_row_unit_bytes: 0,
            state_row_alignment: 0,
            state_row_maximum: 0,
            codec_fields: vec![],
            async_channels: vec![],
            has_external_extents: false,
            engram: EngramRankBytes::default(),
        };
        let table = pwire::EngramTable {
            layer: 1,
            rows: 1024,
            embedding_width: 256,
            scale_block: 32,
            encoding: pwire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
            hash_buffer: "engram_hashes".into(),
            prefetch_buffer: "engram_prefetch".into(),
            hash: Some(pwire::EngramHash {
                method: pwire::engram_hash::Method::EosXorModulo as i32,
                ..Default::default()
            }),
            ..Default::default()
        };
        let catalog = pwire::Engram {
            tables: vec![table],
            ..Default::default()
        };

        // Unpartitioned compact TP4 table (staged heads 4 < full 16 -> per_rank = true):
        // staging and prefetch queue scale by all 4 local ranks, while resident planes stay shared.
        let ranks: Vec<_> = (0..4).map(|r| make_rank(r, 4)).collect();
        let mut profiles: Vec<_> = (0..4).map(make_profile).collect();
        let engram = extract_engram_profile(Some(&catalog), &ranks, &mut profiles).unwrap();
        let expected_lane_staging = ((256 + 8) * 4 * 128 + 4) * 2;
        let expected_lane_prefetch = 768 * 8;
        assert_eq!(engram.shared_staging_bytes, 0);
        assert_eq!(engram.shared_prefetch_queue_bytes, 0);
        for rp in &profiles {
            assert_eq!(rp.engram.staging_bytes, expected_lane_staging);
            assert_eq!(rp.engram.prefetch_queue_bytes, expected_lane_prefetch);
        }
        let total_staging: u64 = profiles.iter().map(|p| p.engram.staging_bytes).sum();
        let total_prefetch: u64 = profiles.iter().map(|p| p.engram.prefetch_queue_bytes).sum();
        assert_eq!(total_staging, expected_lane_staging * 4);
        assert_eq!(total_prefetch, expected_lane_prefetch * 4);

        // Full-head unpartitioned table (heads == 16 -> per_rank = false) counts staging once.
        let full_ranks: Vec<_> = (0..4).map(|r| make_rank(r, 16)).collect();
        let mut full_profiles: Vec<_> = (0..4).map(make_profile).collect();
        let full_engram =
            extract_engram_profile(Some(&catalog), &full_ranks, &mut full_profiles).unwrap();
        assert_eq!(
            full_engram.shared_staging_bytes,
            ((256 + 8) * 16 * 128 + 4) * 2
        );
        assert_eq!(full_engram.shared_prefetch_queue_bytes, expected_lane_prefetch);
        assert!(full_profiles.iter().all(|p| p.engram.staging_bytes == 0));
    }
    #[test]
    fn check_feasibility_rejects_kv_extend_when_pinned_planes_exceed_vram() {
        let mut cap = qwen38_resident(0);
        cap.deployment_id = "sm120-pinned".into();
        cap.architecture = [12, 0];
        cap.page_tokens = 64;
        cap.logical_page_tokens = 64;
        cap.max_sequence_tokens = 1_048_576;
        cap.max_active = 4;
        cap.ranks[0].fixed_device_bytes = 2 * GIB;
        cap.ranks[0].fixed_mapped_host_bytes = 0;
        cap.ranks[0].state_row_unit_bytes = 64 * MIB;
        cap.ranks[0].state_row_alignment = 2 * MIB;
        cap.ranks[0].state_row_maximum = 64;
        // 1 pinned plane (2 MiB/page) + 1 spillable plane (8 MiB/page).
        // Target 262,144 tokens = 4,096 pages => pinned needs 8 GiB VRAM, total needs 40 GiB.
        cap.ranks[0].kv_planes = vec![
            KvPlaneBounds {
                name: "kv_index".into(),
                unit_bytes: 2 * MIB,
                alignment: 2 * MIB,
                maximum: 8192,
                pin_in_device: true,
                replicated: false,
            },
            KvPlaneBounds {
                name: "kv_latent".into(),
                unit_bytes: 8 * MIB,
                alignment: 2 * MIB,
                maximum: 8192,
                pin_in_device: false,
                replicated: false,
            },
        ];
        let small_dev = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: 8 * GIB,
                total: 8 * GIB,
            },
            multi_processor_count: Some(96),
        };
        let host = ram(200 * GIB, 256 * GIB);
        let opts = LoadOptions {
            kv_cache_limit: KvCacheLimit::Memory,
            kv_cache_extend: KvCacheExtend::Tokens(NonZeroU64::new(262_144).unwrap()),
            max_concurrency: Some(1),
            ..LoadOptions::default()
        };
        let res = cap
            .check_feasibility(&[small_dev], host, None, &opts)
            .unwrap();
        match res {
            Feasibility::Infeasible { scope, reason } => {
                assert_eq!(scope, InfeasibilityScope::Device);
                assert!(
                    reason.contains("pinned device KV backing"),
                    "unexpected reason: {reason}"
                );
            }
            Feasibility::Feasible => {
                panic!("deployment whose pinned KV exceeds VRAM must be rejected")
            }
        }

        // Same core on a 16 GiB GPU fits the 8 GiB pinned plane in VRAM and spills 32 GiB to RAM.
        let big_dev = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: 16 * GIB,
                total: 16 * GIB,
            },
            multi_processor_count: Some(96),
        };
        let ok = cap
            .check_feasibility(&[big_dev], host, None, &opts)
            .unwrap();
        assert_eq!(ok, Feasibility::Feasible);

        // Unreported host RAM (MemorySnapshot::default(), total == 0) must still reject
        // pinned VRAM overflow without skipping the check.
        let no_host_res = cap
            .check_feasibility(&[small_dev], MemorySnapshot::default(), None, &opts)
            .unwrap();
        assert!(matches!(
            no_host_res,
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));

        // Tight mixed case: pinned_kv_bytes (8 GiB) fits in max_vram_for_kv, but adding
        // spillable minimum VRAM residency at minimum_pages exceeds max_vram_for_kv.
        let mut tight_cap = cap.clone();
        tight_cap.max_sequence_tokens = 32_768;
        let tight_dev = DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: 13 * GIB,
                total: 13 * GIB,
            },
            multi_processor_count: Some(96),
        };
        let tight_res = tight_cap
            .check_feasibility(&[tight_dev], host, None, &opts)
            .unwrap();
        assert!(matches!(
            tight_res,
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));

        // All-pinned core exceeding VRAM must also be rejected even with 200 GiB free host RAM
        // or unreported host RAM (total == 0).
        cap.ranks[0].kv_planes[1].pin_in_device = true;
        for h in [host, MemorySnapshot::default()] {
            let all_pinned_res = cap
                .check_feasibility(&[big_dev], h, None, &opts)
                .unwrap();
            assert!(matches!(
                all_pinned_res,
                Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    ..
                }
            ));
        }
    }
}
