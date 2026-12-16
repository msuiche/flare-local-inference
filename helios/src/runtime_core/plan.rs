/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Size a core's caches for selected GPUs without initializing CUDA.
//!
//! The loader sizes KV pages from what is free on each GPU after weights, kernels, and graphs
//! are resident. This module reproduces that arithmetic from the core metadata, the serving
//! options, and an assumed free memory per device, so a serving configuration can be judged
//! without a load. Fixed allocations, cache geometry, headroom, and the prefix cache's device
//! share are exact; the memory the CUDA driver takes for loaded modules and instantiated graphs
//! is estimated from the module and graph counts the core declares.

use super::{
    AuthorizedCore, KvCacheExtend, KvCacheLimit, LoadOptions, MemoryLimit,
    format::{Core, Memory, invalid},
    memory::{self, CacheSizingSummary, MemorySnapshot},
    model::Staged,
    protobuf::wire::Capacity,
};
use crate::{Result, startup::StartupProgress};

/// Device memory assumed unavailable to Flare on an otherwise idle GPU before loading: the CUDA
/// context, driver bookkeeping, and the display, measured against the device total the CUDA
/// driver reports (`cuDeviceTotalMem`).
pub const IDLE_DEVICE_RESERVE_BYTES: u64 = 606 << 20;

/// Device memory one rank's load takes beyond its fixed allocations and the per-module and
/// per-node terms: streams, events, graph executables, and page tables of the reserved virtual
/// ranges. 135.875 MiB.
const RUNTIME_BASE_BYTES: u64 = 139_136 << 10;

/// Device memory the driver takes per loaded module beyond its stored image: function
/// descriptors, constant banks, and allocation granularity.
const MODULE_OVERHEAD_BYTES: u64 = 11776;

/// Device memory per instantiated graph node: kernel parameter blocks and launch descriptors
/// uploaded with the graph executable.
const GRAPH_NODE_BYTES: u64 = 3584;

/// Assumed state of one selected GPU before loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedDevice {
    /// The user-visible GPU index.
    pub label: i32,
    pub total_bytes: u64,
    /// Memory assumed free before Flare allocates anything.
    pub free_bytes: u64,
}

/// Driver-managed device memory one rank's kernels and graphs are estimated to take.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeEstimate {
    pub modules: usize,
    /// Stored (compressed) bytes of the module images.
    pub module_bytes: u64,
    /// Bytes of module global variables, which the loader uploads to device memory.
    pub global_bytes: u64,
    pub graphs: usize,
    pub graph_nodes: u64,
    /// The estimate: the per-rank base, globals, stored module images with per-module overhead,
    /// and per-node graph memory.
    pub bytes: u64,
}

/// Estimate the device memory the selected kernels and graphs of `core` take once loaded.
pub(super) fn runtime_estimate(core: &Core) -> RuntimeEstimate {
    let module_bytes = core
        .modules
        .iter()
        .filter_map(|module| core.resources.get(&module.file))
        .map(|span| span.nbytes)
        .sum::<u64>();
    let global_bytes = core
        .modules
        .iter()
        .flat_map(|module| &module.globals)
        .map(|global| global.nbytes as u64)
        .sum::<u64>();
    let graph_nodes = core
        .graphs
        .iter()
        .map(|graph| graph.node_count as u64)
        .sum::<u64>();
    let bytes = RUNTIME_BASE_BYTES
        .saturating_add(global_bytes)
        .saturating_add(module_bytes)
        .saturating_add((core.modules.len() as u64).saturating_mul(MODULE_OVERHEAD_BYTES))
        .saturating_add(graph_nodes.saturating_mul(GRAPH_NODE_BYTES));
    RuntimeEstimate {
        modules: core.modules.len(),
        module_bytes,
        global_bytes,
        graphs: core.graphs.len(),
        graph_nodes,
        bytes,
    }
}

/// One rank's planned device memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankPlan {
    pub device: PlannedDevice,
    /// Device bytes of fixed allocations: weights, execution state, and scratch.
    pub fixed_device_bytes: u64,
    /// Bytes of mapped host allocations.
    pub mapped_host_bytes: u64,
    /// Payload bytes the loader copies into the fixed allocations.
    pub stored_bytes: u64,
    pub runtime: RuntimeEstimate,
    /// Memory left free below the budget: the core reserve or the memory limit's reserve, plus
    /// engine headroom.
    pub headroom_bytes: u64,
    /// Device bytes set aside for host prefix cache transfer streams, intake, and GPU codec
    /// workspace.
    pub prefix_cache_device_bytes: u64,
    /// Memory available for execution rows and KV pages.
    pub cache_budget: u64,
    /// Bytes the planned execution rows and KV pages occupy on this rank.
    pub cache_bytes: u64,
}

/// Host memory the load commits beyond the process itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostPlan {
    /// Mapped host allocations across ranks.
    pub mapped_host_bytes: u64,
    /// Embedding table planes kept in RAM: every plane of a RAM table, the scale plane of a disk
    /// table with resident scales.
    pub engram_resident_bytes: u64,
    /// Pinned staging frames for embedding gathers.
    pub engram_staging_bytes: u64,
    /// Row cache for disk-backed embedding tables.
    pub embedding_cache_bytes: u64,
    /// Configured warm retention memory for prefix checkpoints and prepared inputs.
    pub prefix_cache_memory_bytes: u64,
    /// Host memory the prefix cache occupies in total: retention memory, intake slots, input
    /// index, and codec scratch (excluding `input_window_bytes`).
    pub prefix_cache_host_bytes: u64,
    /// Ordinary memory for serialized prepared image inputs.
    pub input_window_bytes: u64,
}

/// The memory plan of one serving configuration: what the loader would allocate and the KV
/// capacity it would announce, under the assumed free memory of each device.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryPlan {
    pub ranks: Vec<RankPlan>,
    pub host: HostPlan,
    pub active: usize,
    /// Continuation rows one active request needs.
    pub width: u64,
    /// Rows backed for execution: one null row plus `active * width`.
    pub execution_rows: u64,
    /// Total continuation rows, including snapshot slots aliased into KV backing.
    pub rows: u64,
    pub snapshots: u64,
    pub pages: u64,
    /// Tokens per logical page, as the scheduler counts them.
    pub page_tokens: u64,
    pub kv_tokens: u64,
    pub limiting: String,
    /// Cache bytes across ranks, as the "Allocate cache" stage reports.
    pub cache_bytes: u64,
    pub kv_cache_limit: KvCacheLimit,
    pub memory_limit: Option<MemoryLimit>,
}

/// Host-side accounting the plan reports and, on integrated GPUs, the loader would budget.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct EmbeddingAccounting {
    pub resident_bytes: u64,
    pub staging_bytes: u64,
    pub cache_bytes: u64,
}

fn refuse_unmodelled_options(options: &LoadOptions) -> Result<()> {
    if options.prefix_cache.pool.is_some() {
        return Err(invalid(
            "memory planning (--plan-memory) does not model a prefix cache pool; its device charges are known only at registration",
        ));
    }
    if options.kv_cache_extend != KvCacheExtend::Off {
        return Err(invalid(
            "memory planning (--plan-memory) does not model --kv-cache-extend; two-tier host KV extension depends on host RAM and live VMM sizing",
        ));
    }
    Ok(())
}

/// Plan `authorized` on `devices` under `options` without initializing CUDA.
///
/// Every device is treated as discrete: an integrated GPU's shared-memory budget is not modeled.
/// A multi-host core, a prefix cache pool, `--kv-cache-extend` modes other than `off`, and cores
/// declaring `Capacity::DEVICE_POOL` allocations or `Execution.async_transfers` channels are
/// refused, because their capacities depend on rank agreement, pool registration, or host-RAM /
/// dynamic-pool sizing at startup.
pub fn plan_memory(
    authorized: AuthorizedCore,
    devices: &[PlannedDevice],
    options: &LoadOptions,
) -> Result<MemoryPlan> {
    if devices.is_empty() {
        return Err(invalid("memory planning (--plan-memory) requires at least one device"));
    }
    let options = LoadOptions {
        device_labels: Some(devices.iter().map(|device| device.label).collect()),
        ..options.clone()
    };
    let ordinals: Vec<i32> = (0..devices.len() as i32).collect();
    let staged = Staged::prepare(authorized, &ordinals, &options, &StartupProgress::silent())?;
    if staged.cluster.is_some() {
        return Err(invalid(
            "memory planning (--plan-memory) plans a single-host core; multi-host ranks agree on capacity at rendezvous",
        ));
    }
    let embedding = plan_engram_accounting(
        &staged.engram,
        &staged.engram_tokens,
        staged.has_scale_planes,
        staged.staging_bytes,
        &staged.options,
    )?;
    plan_ranks(
        &staged.cores,
        &staged.server_config,
        &staged.options,
        staged.active,
        devices,
        embedding,
    )
}

fn plan_engram_accounting(
    engram: &[(crate::engram::Index, Vec<usize>)],
    engram_tokens: &[usize],
    has_scale_planes: bool,
    staging_bytes: u64,
    options: &LoadOptions,
) -> Result<EmbeddingAccounting> {
    let engram_weight_bytes = engram
        .iter()
        .flat_map(|(index, _)| &index.tables)
        .try_fold(0u64, |bytes, table| {
            bytes
                .checked_add(table.planes.weights.resident_bytes()? as u64)
                .ok_or_else(|| invalid("embedding table weight size overflow"))
        })?;
    let engram_scale_bytes = engram
        .iter()
        .flat_map(|(index, _)| &index.tables)
        .filter_map(|table| table.planes.scales.as_ref())
        .try_fold(0u64, |bytes, plane| {
            bytes
                .checked_add(plane.resident_bytes()? as u64)
                .ok_or_else(|| invalid("embedding table scale size overflow"))
        })?;
    let engram_prefetch_queue_bytes =
        engram.iter().try_fold(0u64, |total, (index, ranks)| {
            total
                .checked_add(crate::engram::prefetch_queue_bytes(index, ranks.len())?)
                .ok_or_else(|| invalid("Engram prefetch queue size overflow"))
        })?;
    let base_engram_plan = memory::plan_engram_host_memory(
        !engram.is_empty(),
        has_scale_planes,
        engram_weight_bytes,
        engram_scale_bytes,
        staging_bytes,
        engram_prefetch_queue_bytes,
        false,
        options,
    )?;
    let (engram_plan, _, _, _) =
        memory::refine_hybrid_engram_plan(base_engram_plan, engram, engram_tokens, false, options)?;
    Ok(EmbeddingAccounting {
        resident_bytes: engram_plan.resident_bytes,
        staging_bytes,
        cache_bytes: engram_plan.cache_bytes,
    })
}

/// Size caches for `cores` as the loader would, from assumed device memory instead of
/// observed memory.
pub(super) fn plan_ranks(
    cores: &[Core],
    server_config: &serde_json::Value,
    options: &LoadOptions,
    active: usize,
    devices: &[PlannedDevice],
    embedding: EmbeddingAccounting,
) -> Result<MemoryPlan> {
    if cores.len() != devices.len() {
        return Err(invalid(
            "planned device count must match the core's ranks",
        ));
    }
    refuse_unmodelled_options(options)?;
    if cores.iter().any(|core| {
        core.allocations.iter().any(|allocation| {
            allocation
                .sizing
                .as_ref()
                .is_some_and(|sizing| sizing.capacity == Capacity::DevicePool as i32)
        })
    }) {
        return Err(invalid(
            "memory planning (--plan-memory) does not model cores declaring Capacity::DEVICE_POOL allocations (--pool-vram)",
        ));
    }
    if cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| !execution.async_transfers.is_empty())
    }) {
        return Err(invalid(
            "memory planning (--plan-memory) does not model cores declaring Execution.async_transfers channels (--pool-ram)",
        ));
    }
    for device in devices {
        if device.free_bytes > device.total_bytes {
            return Err(invalid(format!(
                "GPU {} assumed free memory ({} bytes) exceeds total device memory ({} bytes)",
                device.label, device.free_bytes, device.total_bytes
            )));
        }
    }
    let CacheSizingSummary {
        reserve,
        page_tokens,
        contract,
        width,
        input_window,
        offload_bytes,
        offload_host,
    } = memory::cache_sizing(cores, server_config, options, active)?;
    let headroom = match options.memory_limit {
        None => reserve,
        Some(MemoryLimit::Reserve(user)) => user,
        Some(_) => 0,
    };
    let mut ranks = Vec::with_capacity(cores.len());
    let mut available = Vec::with_capacity(cores.len());
    let mut host = HostPlan {
        engram_resident_bytes: embedding.resident_bytes,
        engram_staging_bytes: embedding.staging_bytes,
        embedding_cache_bytes: embedding.cache_bytes,
        prefix_cache_memory_bytes: options.prefix_cache.memory_bytes.unwrap_or(0),
        prefix_cache_host_bytes: offload_host,
        input_window_bytes: input_window,
        ..Default::default()
    };
    for (core, &device) in cores.iter().zip(devices) {
        let fixed_device_bytes = memory::fixed_bytes(core, false)?;
        let (mut mapped_host_bytes, mut stored_bytes) = (0u64, 0u64);
        for allocation in &core.allocations {
            if matches!(allocation.memory, Memory::MappedHost) {
                mapped_host_bytes += allocation.nbytes as u64;
            }
            stored_bytes += allocation.stored_bytes() as u64;
        }
        host.mapped_host_bytes += mapped_host_bytes;
        let runtime = runtime_estimate(core);
        let loaded = fixed_device_bytes
            .checked_add(runtime.bytes)
            .ok_or_else(|| invalid("loaded memory footprint overflows the device budget"))?;
        let snapshot = MemorySnapshot {
            free: device.free_bytes.saturating_sub(loaded),
            total: device.total_bytes,
        };
        let cache_budget = memory::limited_budget(
            snapshot,
            loaded,
            options.memory_limit,
            reserve,
            false,
            offload_bytes,
        )?;
        available.push(cache_budget);
        ranks.push(RankPlan {
            device,
            fixed_device_bytes,
            mapped_host_bytes,
            stored_bytes,
            runtime,
            headroom_bytes: headroom,
            prefix_cache_device_bytes: offload_bytes,
            cache_budget,
            cache_bytes: 0,
        });
    }
    let context = server_config["max_sequence_tokens"]
        .as_u64()
        .ok_or_else(|| invalid("model requires a prepared context ceiling"))?;
    let ceiling = if page_tokens == 0 {
        None
    } else {
        memory::page_ceiling(options.kv_cache_limit, context, active as u64, &contract)?
    };
    let (rows, pages, snapshots) = memory::capacities(
        cores,
        &available,
        active as u64,
        width,
        page_tokens,
        ceiling,
        |_, _| Some(0),
    )?;
    let execution_rows = rows - snapshots;
    let mut cache_bytes = 0u64;
    for (rank, core) in ranks.iter_mut().zip(cores) {
        rank.cache_bytes = memory::rank_cache_bytes(core, execution_rows, pages)?;
        cache_bytes += rank.cache_bytes;
    }
    let logical_page_tokens = contract.cache.page_tokens as u64;
    Ok(MemoryPlan {
        ranks,
        host,
        active,
        width,
        execution_rows,
        rows,
        snapshots,
        pages,
        page_tokens: logical_page_tokens,
        kv_tokens: pages * logical_page_tokens,
        limiting: memory::limiting_factor(cores, ceiling, pages, options.kv_cache_limit),
        cache_bytes,
        kv_cache_limit: options.kv_cache_limit,
        memory_limit: options.memory_limit,
    })
}

/// Total memory of each selected CUDA device, by ordinal under the process's device visibility,
/// read through the driver without creating a context or allocating device memory.
pub fn device_total_memory(ordinals: &[i32]) -> Result<Vec<u64>> {
    let driver = super::driver::Driver::load()?;
    // SAFETY: Driver signatures are checked against cuda.h; the output storage is valid, and
    // cuInit precedes every device query.
    unsafe {
        driver.check("cuInit", (driver.init)(0))?;
        ordinals
            .iter()
            .map(|&ordinal| {
                let (mut device, mut total) = (0, 0usize);
                driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
                driver.check(
                    "cuDeviceTotalMem_v2",
                    (driver.device_total_memory)(&mut total, device),
                )?;
                Ok(total as u64)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        format::{Allocation, Context, Global, Graph, Module},
        protobuf::wire,
    };
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn allocation(
        name: &str,
        nbytes: usize,
        memory: Memory,
        sizing: Option<wire::Sizing>,
    ) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 65536,
            file: None,
            data_spans: if sizing.is_none() && nbytes > 0 {
                vec![[0, nbytes]]
            } else {
                vec![]
            },
            sources: vec![],
            relocations: vec![],
            address: Some(0x200000000000),
            memory,
            sizing,
        }
    }

    fn core(weights: usize, row_bytes: u64, page_bytes: u64) -> Core {
        let mut resources = std::collections::HashMap::new();
        for (file, nbytes) in [("a.cubin", 1000u64), ("b.cubin", 2000)] {
            resources.insert(
                file.to_owned(),
                wire::Span {
                    nbytes,
                    ..Default::default()
                },
            );
        }
        Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            external_extents: vec![],
            strided_initializers: vec![],
            modules: [("a", "a.cubin", 100usize), ("b", "b.cubin", 0)]
                .into_iter()
                .map(|(name, file, global)| Module {
                    name: name.into(),
                    file: file.into(),
                    globals: (global > 0)
                        .then(|| Global {
                            symbol: "table".into(),
                            file: "table.bin".into(),
                            nbytes: global,
                            relocations: vec![],
                        })
                        .into_iter()
                        .collect(),
                })
                .collect(),
            functions: vec![],
            graphs: [10usize, 20, 30]
                .into_iter()
                .enumerate()
                .map(|(index, node_count)| Graph {
                    name: format!("graph-{index}"),
                    flags: 0,
                    resource: format!("graph-{index}"),
                    node_count,
                    edge_count: node_count.saturating_sub(1),
                    functions: vec![],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                })
                .collect(),
            reservations: vec![],
            execution: Some(wire::Execution {
                abi_version: crate::execution::ABI_VERSION,
                max_active: 4,
                graphs: vec![wire::ExecutionGraph {
                    name: "Decode-1-1".into(),
                    kind: "decode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: 1,
                    token_capacity: 1,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            context: Context::default(),
            allocations: vec![
                allocation("weights", weights, Memory::Device, None),
                allocation("extra-device", 4096, Memory::Device, None),
                allocation("host-table", 2 << 20, Memory::MappedHost, None),
                allocation(
                    "state",
                    0,
                    Memory::Device,
                    Some(wire::Sizing {
                        capacity: 0,
                        unit_bytes: row_bytes,
                        minimum: 0,
                        maximum: 4096,
                        pin_in_device: false,
                    }),
                ),
                allocation(
                    "kv",
                    0,
                    Memory::Device,
                    Some(wire::Sizing {
                        capacity: 1,
                        unit_bytes: page_bytes,
                        minimum: 0,
                        maximum: 100_000,
                        pin_in_device: false,
                    }),
                ),
            ],
        }
    }

    fn server_config() -> serde_json::Value {
        serde_json::json!({
            "model_contract": serde_json::to_value(crate::model::testing::metadata()).unwrap(),
            "page_tokens": 64,
            "max_sequence_tokens": 64 * 1000,
            "reserve_bytes": 0,
        })
    }

    fn device(label: i32, free: u64) -> PlannedDevice {
        PlannedDevice {
            label,
            total_bytes: 32 * GIB,
            free_bytes: free,
        }
    }

    #[test]
    fn runtime_estimate_counts_selected_modules_globals_and_graph_nodes() {
        let estimate = runtime_estimate(&core(1 << 30, 4096, 1 << 20));
        assert_eq!(
            estimate,
            RuntimeEstimate {
                modules: 2,
                module_bytes: 3000,
                global_bytes: 100,
                graphs: 3,
                graph_nodes: 60,
                bytes: RUNTIME_BASE_BYTES
                    + 100
                    + 3000
                    + 2 * MODULE_OVERHEAD_BYTES
                    + 60 * GRAPH_NODE_BYTES,
            }
        );
        let empty = runtime_estimate(&Core {
            modules: vec![],
            graphs: vec![],
            ..core(0, 4096, 1 << 20)
        });
        assert_eq!(empty.bytes, RUNTIME_BASE_BYTES);
    }

    #[test]
    fn plan_budgets_each_rank_from_assumed_free_memory_and_sizes_pages_for_the_smallest() {
        let cores = [
            core(10 * GIB as usize, 4096, 1 << 20),
            core(11 * GIB as usize, 4096, 1 << 20),
        ];
        let devices = [device(0, 20 * GIB), device(1, 20 * GIB)];
        let options = LoadOptions::default();
        let embedding = EmbeddingAccounting {
            resident_bytes: 7,
            staging_bytes: 8,
            cache_bytes: 9,
        };
        let plan = plan_ranks(
            &cores,
            &server_config(),
            &options,
            4,
            &devices,
            embedding,
        )
        .unwrap();
        assert_eq!(plan.ranks.len(), 2);
        for (rank, core) in plan.ranks.iter().zip(&cores) {
            let fixed = core.allocations[0].nbytes as u64 + 4096;
            assert_eq!(rank.fixed_device_bytes, fixed);
            assert_eq!(rank.mapped_host_bytes, 2 << 20);
            assert_eq!(rank.stored_bytes, fixed + (2 << 20));
            assert_eq!(rank.runtime, runtime_estimate(core));
            assert_eq!(rank.headroom_bytes, memory::HEADROOM_BYTES);
            assert_eq!(rank.prefix_cache_device_bytes, 0);
            assert_eq!(
                rank.cache_budget,
                20 * GIB - fixed - rank.runtime.bytes - memory::HEADROOM_BYTES
            );
            assert_eq!(
                rank.cache_bytes,
                memory::rank_cache_bytes(core, plan.execution_rows, plan.pages).unwrap()
            );
            assert!(rank.cache_bytes <= rank.cache_budget);
        }
        let tight = &plan.ranks[1];
        assert_eq!(plan.execution_rows, 1 + 4);
        assert!(tight.cache_budget - tight.cache_bytes < MIB + 65536);
        assert_eq!(plan.rows, plan.execution_rows + plan.snapshots);
        assert_eq!(plan.kv_tokens, plan.pages * 64);
        assert_eq!(plan.page_tokens, 64);
        assert_eq!(plan.limiting, "memory");
        assert_eq!(
            plan.cache_bytes,
            plan.ranks.iter().map(|r| r.cache_bytes).sum::<u64>()
        );
        assert_eq!(
            plan.host,
            HostPlan {
                mapped_host_bytes: 2 * (2 << 20),
                engram_resident_bytes: 7,
                engram_staging_bytes: 8,
                embedding_cache_bytes: 9,
                ..Default::default()
            }
        );
        let even = plan_ranks(
            &cores,
            &server_config(),
            &options,
            4,
            &[device(0, 20 * GIB), device(1, 21 * GIB)],
            embedding,
        )
        .unwrap();
        assert_eq!(even.pages, plan.pages + 1024);
    }

    #[test]
    fn plan_applies_memory_limits_kv_ceilings_and_prefix_cache_headroom() {
        let cores = [core(10 * GIB as usize, 4096, 1 << 20)];
        let devices = [device(0, 20 * GIB)];
        let config = server_config();
        let base = plan_ranks(
            &cores,
            &config,
            &LoadOptions::default(),
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        let reserve = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                memory_limit: Some(MemoryLimit::Reserve(GIB)),
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert_eq!(reserve.ranks[0].headroom_bytes, GIB);
        assert_eq!(
            reserve.ranks[0].cache_budget,
            base.ranks[0].cache_budget + memory::HEADROOM_BYTES - GIB
        );
        assert_eq!(
            reserve.pages,
            base.pages - (GIB - memory::HEADROOM_BYTES) / (1 << 20)
        );
        let occupied = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                memory_limit: Some(MemoryLimit::Bytes(12 * GIB)),
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        let loaded = base.ranks[0].fixed_device_bytes + base.ranks[0].runtime.bytes;
        assert_eq!(occupied.ranks[0].cache_budget, 12 * GIB - loaded);
        assert!(
            plan_ranks(
                &cores,
                &config,
                &LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(10 * GIB)),
                    ..Default::default()
                },
                4,
                &devices,
                Default::default(),
            )
            .is_err()
        );
        let capped = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                kv_cache_limit: KvCacheLimit::Context,
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert_eq!((capped.pages, capped.limiting.as_str()), (1000, "context"));
        let warm = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: crate::offload::PrefixCacheOffload {
                    memory_bytes: Some(4 * GIB),
                    ..Default::default()
                },
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert!(warm.ranks[0].prefix_cache_device_bytes > 0);
        assert_eq!(
            warm.ranks[0].cache_budget,
            base.ranks[0].cache_budget - warm.ranks[0].prefix_cache_device_bytes
        );
        assert!(warm.pages < base.pages);
        assert_eq!(warm.host.prefix_cache_memory_bytes, 4 * GIB);
        assert_eq!(warm.host.prefix_cache_host_bytes, 4 * GIB);
        let warm_disk = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: crate::offload::PrefixCacheOffload {
                    memory_bytes: Some(4 * GIB),
                    disk: Some(std::path::PathBuf::from("/tmp/plan-disk")),
                    disk_limit: Some(8 * GIB),
                    ..Default::default()
                },
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert!(warm_disk.host.prefix_cache_host_bytes > 4 * GIB);
        assert!(
            plan_ranks(
                &cores,
                &config,
                &LoadOptions::default(),
                4,
                &[],
                Default::default()
            )
            .is_err()
        );
        let oversized_free = [PlannedDevice {
            label: 0,
            total_bytes: 32 * GIB,
            free_bytes: 40 * GIB,
        }];
        let err = plan_ranks(
            &cores,
            &config,
            &LoadOptions::default(),
            4,
            &oversized_free,
            Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("exceeds total device memory"),
            "unexpected error for free_bytes > total_bytes: {err}"
        );
    }

    #[test]
    fn plan_rejects_kv_cache_extend_and_dynamic_pool_cores() {
        let cores = [core(10 * GIB as usize, 4096, 1 << 20)];
        let devices = [device(0, 20 * GIB)];
        let config = server_config();

        for extend in [
            KvCacheExtend::Auto,
            KvCacheExtend::Ram,
            KvCacheExtend::Tokens(std::num::NonZeroU64::new(65_536).unwrap()),
        ] {
            let err = plan_ranks(
                &cores,
                &config,
                &LoadOptions {
                    kv_cache_extend: extend,
                    ..Default::default()
                },
                4,
                &devices,
                Default::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("--kv-cache-extend"),
                "expected --kv-cache-extend refusal for {extend:?}, got: {err}"
            );
        }

        let mut device_pool_core = core(10 * GIB as usize, 4096, 1 << 20);
        device_pool_core.allocations.push(allocation(
            "expert-pool",
            0,
            Memory::Device,
            Some(wire::Sizing {
                capacity: Capacity::DevicePool as i32,
                unit_bytes: 1 << 20,
                minimum: 16,
                maximum: 1024,
                pin_in_device: false,
            }),
        ));
        let err = plan_ranks(
            &[device_pool_core],
            &config,
            &LoadOptions::default(),
            4,
            &devices,
            Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("DEVICE_POOL"),
            "expected DEVICE_POOL refusal, got: {err}"
        );

        let mut async_transfer_core = core(10 * GIB as usize, 4096, 1 << 20);
        async_transfer_core
            .execution
            .as_mut()
            .unwrap()
            .async_transfers
            .push(wire::AsyncTransfer {
                name: "experts".into(),
                ..Default::default()
            });
        let err = plan_ranks(
            &[async_transfer_core],
            &config,
            &LoadOptions::default(),
            4,
            &devices,
            Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("async_transfers"),
            "expected async_transfers refusal, got: {err}"
        );
    }

    fn codec_core_and_config(row_bytes: u64, page_bytes: u64) -> (Core, serde_json::Value) {
        let mut c = core(10 * GIB as usize, row_bytes, page_bytes);
        c.execution.as_mut().unwrap().buffers.extend([
            wire::Buffer {
                name: "state_view".into(),
                nbytes: row_bytes,
                reference: Some(wire::Reference {
                    allocation: "state".into(),
                    offset: 0,
                }),
                ..Default::default()
            },
            wire::Buffer {
                name: "kv_view".into(),
                nbytes: page_bytes,
                reference: Some(wire::Reference {
                    allocation: "kv".into(),
                    offset: 0,
                }),
                ..Default::default()
            },
        ]);
        let mut contract = crate::model::testing::metadata();
        contract.cache.codec_layout = Some(crate::model::contract::CodecLayout {
            revision: 1,
            gpu_module: None,
            fields: vec![
                crate::model::contract::CodecField {
                    buffer: "state_view".into(),
                    offset: 0,
                    length: row_bytes,
                    encoding: 0,
                },
                crate::model::contract::CodecField {
                    buffer: "kv_view".into(),
                    offset: 0,
                    length: page_bytes,
                    encoding: 0,
                },
            ],
        });
        let config = serde_json::json!({
            "model_contract": serde_json::to_value(contract).unwrap(),
            "page_tokens": 64,
            "max_sequence_tokens": 64 * 1000,
            "reserve_bytes": 0,
        });
        (c, config)
    }

    #[test]
    fn plan_accounts_for_gpu_and_cpu_kv_compression_and_validates_codec_profile() {
        let (c, config) = codec_core_and_config(4096, 1 << 20);
        let cores = [c];
        let devices = [device(0, 20 * GIB)];
        let uncompressed_cfg = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(4 * GIB),
            ..Default::default()
        };
        let uncompressed = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: uncompressed_cfg.clone(),
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();

        let gpu_cfg = crate::offload::PrefixCacheOffload {
            compression: crate::offload::KvCompression::Gpu,
            ..uncompressed_cfg.clone()
        };
        let gpu = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: gpu_cfg.clone(),
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();

        // Independently derive the GPU codec workspace and host restore scratch from the
        // geometry, matching `plan_prefix_cache_overhead`.
        let contract: crate::model::PreparedContract =
            serde_json::from_value(config["model_contract"].clone()).unwrap();
        let mut geom = memory::cache_geometry(
            &cores[0],
            contract.cache.page_tokens as u64,
            5,
            1,
            contract.cache.codec_layout.as_ref(),
        )
        .unwrap();
        geom.placement = crate::offload::KvCompression::Gpu;
        let [page_plan, row_plan] = flare_selene::shared::codec_layout::plans(&geom).unwrap();
        let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page_plan).unwrap();
        let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row_plan).unwrap();
        let workspace =
            flare_selene::shared::gpu_codec::GpuPlan::workspace_bytes_estimate_pair(
                &page_gpu, &row_gpu,
            );
        assert!(
            workspace > 8 * MIB,
            "expected GPU codec workspace beyond 8 MiB cubin headroom, got {workspace}"
        );
        let (gpu_base_device, _) = gpu_cfg
            .headroom_with_inputs_for_budget(
                1,
                &flare_selene::Layout::new(&[geom.clone()]).unwrap(),
                crate::offload::PrepareInputs {
                    max_active: 4,
                    input_staging: 0,
                    shard: None,
                    integrated: false,
                    max_sequence_pages: std::num::NonZeroU64::new(1000),
                },
                None,
                flare_selene::offload::host_pool_budget(4 * GIB).unwrap(),
            )
            .unwrap();
        assert_eq!(gpu.ranks[0].prefix_cache_device_bytes, gpu_base_device + workspace);
        let device_delta =
            gpu.ranks[0].prefix_cache_device_bytes - uncompressed.ranks[0].prefix_cache_device_bytes;
        assert!(device_delta >= workspace);
        assert_eq!(
            gpu.ranks[0].cache_budget,
            uncompressed.ranks[0].cache_budget - device_delta
        );
        assert!(gpu.pages < uncompressed.pages);
        let gpu_staging = page_plan.original_bytes().max(row_plan.original_bytes()) as u64;
        let gpu_batch =
            flare_selene::shared::gpu_codec::GpuPlan::page_batch_cap(&page_gpu, &row_gpu);
        let gpu_encode =
            (page_gpu.max_packet() * gpu_batch).max(row_gpu.max_packet()) as u64 + (1 << 20);
        assert_eq!(
            gpu.host.prefix_cache_host_bytes,
            uncompressed.host.prefix_cache_host_bytes + gpu_staging + gpu_encode
        );

        let cpu = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: crate::offload::PrefixCacheOffload {
                    compression: crate::offload::KvCompression::Cpu,
                    ..uncompressed_cfg.clone()
                },
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            cpu.ranks[0].prefix_cache_device_bytes,
            uncompressed.ranks[0].prefix_cache_device_bytes
        );
        assert_eq!(cpu.ranks[0].cache_budget, uncompressed.ranks[0].cache_budget);
        let cpu_host_overhead =
            cpu.host.prefix_cache_host_bytes - uncompressed.host.prefix_cache_host_bytes;
        assert!(
            cpu_host_overhead >= flare_selene::memory::CPU_COMPRESS_PAGE_SCRATCH_BYTES as u64,
            "expected CPU codec host scratch >= 16 MiB, got {cpu_host_overhead}"
        );

        // Compression without any offload tier is rejected via `validate_compression`.
        let err = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: crate::offload::PrefixCacheOffload {
                    compression: crate::offload::KvCompression::Gpu,
                    ..Default::default()
                },
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("requires an offload tier"),
            "unexpected error for compression without offload tier: {err}"
        );

        // Invalid codec profile (missing KV plane field) is caught by `checked_profile`.
        let mut bad_contract = contract;
        bad_contract
            .cache
            .codec_layout
            .as_mut()
            .unwrap()
            .fields
            .retain(|field| field.buffer != "kv_view");
        let mut bad_config = config;
        bad_config["model_contract"] = serde_json::to_value(bad_contract).unwrap();
        let err = plan_ranks(
            &cores,
            &bad_config,
            &LoadOptions {
                prefix_cache: gpu_cfg,
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("no field for plane"),
            "expected checked_profile error for missing plane field, got: {err}"
        );
    }

    #[test]
    fn plan_does_not_double_count_vision_input_window() {
        let mut vision_core = core(10 * GIB as usize, 4096, 1 << 20);
        let image_bytes = 16 * MIB;
        vision_core
            .execution
            .as_mut()
            .unwrap()
            .buffers
            .push(wire::Buffer {
                name: "image_patches".into(),
                nbytes: image_bytes,
                ..Default::default()
            });
        let mut contract = crate::model::testing::metadata();
        contract.vision = crate::model::VisionCapabilities {
            feature_slots: 1,
            features_per_request: 1024,
            max_images: 8,
            patches_per_feature: 4,
            patch_capacities: vec![1024, 4096],
            patch_features: 0,
        };
        contract
            .graphs
            .iter_mut()
            .find(|graph| graph.graph == "Decode-1-1")
            .unwrap()
            .inputs
            .push(crate::model::testing::binding(
                "image_patches",
                crate::model::contract::ValueSource::ImageTensor,
                crate::model::contract::InputIndexing::PackedToken,
                0,
                0,
            ));
        let config = serde_json::json!({
            "model_contract": serde_json::to_value(&contract).unwrap(),
            "page_tokens": 64,
            "max_sequence_tokens": 64 * 1000,
            "reserve_bytes": 0,
        });
        let cores = [vision_core];
        let devices = [device(0, 20 * GIB)];
        let expected_input_window = image_bytes + 4096;

        let no_offload = plan_ranks(
            &cores,
            &config,
            &LoadOptions::default(),
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert_eq!(no_offload.host.input_window_bytes, expected_input_window);
        assert_eq!(no_offload.host.prefix_cache_host_bytes, 0);

        let warm = plan_ranks(
            &cores,
            &config,
            &LoadOptions {
                prefix_cache: crate::offload::PrefixCacheOffload {
                    memory_bytes: Some(4 * GIB),
                    ..Default::default()
                },
                ..Default::default()
            },
            4,
            &devices,
            Default::default(),
        )
        .unwrap();
        assert_eq!(warm.host.input_window_bytes, expected_input_window);
        // `prefix_cache_host_bytes` accounts for retention memory + index headroom (and codec
        // scratch when enabled) without double-counting `input_window_bytes`.
        assert_eq!(
            warm.host.prefix_cache_host_bytes,
            4 * GIB + flare_selene::input::INDEX_HEADROOM_BYTES
        );

        #[cfg(feature = "images")]
        {
            // Verify `cache_sizing` uses `ImageLimits::for_vision` (not `ImageLimits::default()`)
            // when `contract.vision.enabled()` is true.
            let mut invalid_vision = contract;
            invalid_vision.vision.patch_capacities.clear();
            let mut bad_config = config;
            bad_config["model_contract"] = serde_json::to_value(invalid_vision).unwrap();
            let err = plan_ranks(
                &cores,
                &bad_config,
                &LoadOptions::default(),
                4,
                &devices,
                Default::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("captured patch capacity"),
                "expected ImageLimits::for_vision error, got: {err}"
            );
        }
    }

    #[test]
    fn plan_engram_accounting_refines_hybrid_tables() {
        use crate::engram::{Index, Plane, Planes, Storage, Table};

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
        let engram = vec![(
            Index {
                tables: vec![
                    make_table(14, 200 << 20, 10 << 20),
                    make_table(1, 100 << 20, 5 << 20),
                ],
            },
            vec![0usize],
        )];
        let mut opts = LoadOptions::default();
        opts.embedding_table_storage = Some(Storage::Hybrid);
        opts.embedding_table_cache_bytes = Some(150 << 20);
        // Discrete default (`integrated=false`) sets resident_scales=true, so L1 (100 MiB weights)
        // promotes into RAM alongside both scale planes (15 MiB) and 50 MiB remains for L14's cache.
        let partial = plan_engram_accounting(&engram, &[64], true, 8 << 20, &opts).unwrap();
        assert_eq!(partial.resident_bytes, (100 + 5 + 10) << 20);
        assert_eq!(partial.cache_bytes, 50 << 20);
        assert_eq!(partial.staging_bytes, 8 << 20);

        // Sub-minimum post-promotion leftover reports 0 cache_bytes in --plan-memory.
        opts.embedding_table_cache_bytes = Some((100 << 20) + 1024);
        let clamped = plan_engram_accounting(&engram, &[64], true, 8 << 20, &opts).unwrap();
        assert_eq!(clamped.resident_bytes, (100 + 5 + 10) << 20);
        assert_eq!(clamped.cache_bytes, 0);

        // When all tables fit, resident_bytes covers every weight+scale plane and cache_bytes is 0.
        opts.embedding_table_cache_bytes = Some(400 << 20);
        let full = plan_engram_accounting(&engram, &[64], true, 8 << 20, &opts).unwrap();
        assert_eq!(full.resident_bytes, (300 + 15) << 20);
        assert_eq!(full.cache_bytes, 0);

        // Verify plan_ranks propagates refined hybrid accounting into HostPlan.
        let cores = [core(10 * GIB as usize, 4096, 1 << 20)];
        let devices = [device(0, 20 * GIB)];
        let plan = plan_ranks(&cores, &server_config(), &opts, 4, &devices, partial).unwrap();
        assert_eq!(plan.host.engram_resident_bytes, (100 + 5 + 10) << 20);
        assert_eq!(plan.host.embedding_cache_bytes, 50 << 20);
        assert_eq!(plan.host.engram_staging_bytes, 8 << 20);
    }
}
