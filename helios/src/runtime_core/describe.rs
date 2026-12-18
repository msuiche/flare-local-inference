/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A verified core's signed metadata as one JSON document: the facts a reader of the model
//! card, an operator sizing a host, or a client tuning requests may want, read from the index
//! alone. Nothing here authorizes the core, touches a GPU, or reads stored weights.

use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::{
    format::{Core, Memory as CoreMemory, invalid},
    protobuf::wire::{self, Memory},
};
use crate::{Result, core::schema::wire as pwire};

/// Detail sections included in core inspection output.
#[derive(Clone, Copy, Debug, Default)]
pub struct InspectionOptions {
    pub memory_map: bool,
    pub graphs: bool,
    pub frontend: bool,
    pub all: bool,
}

impl super::protection::LegacyVerified {
    /// Describe the core from its verified index. Enumerations appear by name; byte counts
    /// are exact; every rank bundle the copy holds is listed in index order. The document does
    /// not name the file, which the caller knows by the path it opened.
    pub fn describe(&self, options: InspectionOptions) -> Result<Value> {
        let index = &self.index;
        let publisher = self.publisher();
        let primary_bytes = self
            .archive
            .file
            .metadata()
            .map(|m| m.len())
            .map_err(|e| invalid(format!("cannot stat the core: {e}")))?;
        let companions: Vec<Value> = self
            .archive
            .files
            .iter()
            .filter(|(name, _)| !name.is_empty())
            .map(|(name, file)| json!({"name": name, "bytes": file.length}))
            .collect();
        let mut value = describe_index(index, options, self.verified_rank())?;
        value["core"] = json!({
            "signatures_verified": true,
            "format_version": index.version,
            "bytes": primary_bytes,
            "companions": companions,
            "ranks": index.ranks.len(),
            "cluster": index.cluster.as_ref().map(|c| json!({
                "world": c.world, "export_id": c.export_id,
            })),
            "publisher": {
                "name": publisher.name,
                "namespace": publisher.namespace,
                "fingerprint": publisher.fingerprint(),
                "development": publisher.development,
            },
            "official_source": self.official_source(),
            "license": self.license().map(|l| json!({"name": l.name, "link": l.link})),
        });
        Ok(value)
    }
}

#[allow(deprecated)]
struct DescribeSections<'a> {
    contract: &'a wire::ServingContract,
    frontend: &'a wire::FrontendSettings,
    sampling: Option<&'a wire::DefaultSamplingParameters>,
    preparation: Option<&'a wire::PreparationManifest>,
    rebuild: Option<&'a wire::RebuildManifest>,
    first_rank_max_active: Option<u64>,
    kv_page_bytes: u64,
    state_row_bytes: u64,
    max_pages: Option<u64>,
    assets: Vec<Value>,
    engram: Option<Value>,
    ranks: Vec<Value>,
}

fn describe_common(sections: DescribeSections<'_>, options: InspectionOptions) -> Result<Value> {
    let contract = sections.contract;
    let model = contract
        .model_contract
        .as_ref()
        .ok_or_else(|| invalid("model core lacks a model contract"))?;
    let frontend = sections.frontend;
    let sampling = sections.sampling;
    let mut value = json!({
        // Preparation metadata is optional and never supplies serving policy. Cores
        // without it, including version 4 exports, retain their complete serving contract.
        "preparation": sections.preparation.map(super::preparation::preparation_json),
        "rebuild": sections.rebuild,
        "model": {
            "model_id": contract.model_id,
            "identity": contract.identity,
            "served_names": contract.served_names,
            "vocabulary": model.vocabulary,
            "input_vocabulary": model.input_vocabulary,
            "max_sequence_tokens": contract.max_sequence_tokens,
            "prefill_chunk_size": contract.prefill_chunk_size,
            "max_active": contract.max_active.or(sections.first_rank_max_active),
            "max_new_tokens": contract.max_new_tokens,
            "decode_weight_bytes": contract.decode_weight_bytes,
            "reserve_bytes": contract.reserve_bytes,
            "queue_capacity": contract.queue_capacity,
            "frontend_workers": contract.frontend_workers,
            "max_body_bytes": contract.max_body_bytes,
            "context_hint": contract.context_hint,
            "capacity_hint": contract.capacity_hint,
        },
        "cache": {
            "page_tokens": contract.page_tokens,
            "pages": contract.pages,
            "state_rows": contract.state_rows,
            "snapshots": contract.snapshots,
            "regions": model.cache.as_ref().map(|cache| cache.regions.iter().map(|r| json!({
                "kind": wire::HistoryKind::try_from(r.kind).map_or("UNKNOWN", |k| k.as_str_name()),
                "tokens_per_record": r.tokens_per_record,
                "window_tokens": r.window_tokens,
                "stride_bytes": r.storage.as_ref().map_or(0, |s| s.stride),
                "nbytes": r.storage.as_ref().map_or(0, |s| s.nbytes),
            })).collect::<Vec<_>>()).unwrap_or_default(),
        },
        "speculation": {
            "widths": contract.speculative_widths,
            "fixed_width": contract.speculative_fixed_width,
            "token_capacity": contract.speculative_token_capacity,
        },
        "sampling_defaults": sampling.map(|sampling| json!({
            "seed": sampling.seed,
            "temperature": sampling.temperature,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "min_p": sampling.min_p,
            "repetition_penalty": sampling.repetition_penalty,
            "presence_penalty": sampling.presence_penalty,
            "frequency_penalty": sampling.frequency_penalty,
            "ranges": sampling.ranges,
        })),
        "frontend": frontend_json(frontend, model.frontend.as_ref()),
        "vision": vision_json(
            model.vision.as_ref(), frontend,
            (contract.max_sequence_tokens > 0).then_some(contract.max_sequence_tokens),
        ),
        "assets": sections.assets,
        "engram": sections.engram,
        "ranks": sections.ranks,
        "graph_contracts": model.graphs.iter().map(|g| json!({
            "graph": g.graph,
            "kind": wire::GraphOperation::try_from(g.kind).map_or("UNKNOWN", |k| k.as_str_name()),
            "state_rows_per_request": g.state_rows_per_request,
            "embedding_tables": g.embedding_tables,
        })).collect::<Vec<_>>(),
    });
    value["cache"]["kv_page_bytes"] = sections.kv_page_bytes.into();
    value["cache"]["state_row_bytes"] = sections.state_row_bytes.into();
    value["cache"]["max_pages"] = sections.max_pages.unwrap_or(contract.pages).into();
    value["cache"]["history_kinds"] = json!(
        model
            .cache
            .as_ref()
            .map(|cache| cache
                .regions
                .iter()
                .map(|r| wire::HistoryKind::try_from(r.kind).map_or("UNKNOWN", |k| k.as_str_name()))
                .collect::<std::collections::BTreeSet<_>>())
            .unwrap_or_default()
    );
    if !options.frontend && !options.all {
        for key in ["frontend", "vision", "engram", "assets"] {
            value.as_object_mut().unwrap().remove(key);
        }
    }
    if options.all {
        value["contract"] = json!(contract);
    } else {
        value.as_object_mut().unwrap().remove("graph_contracts");
        value["cache"].as_object_mut().unwrap().remove("regions");
    }
    Ok(value)
}

fn accumulate_sizing(
    sizing: Option<&wire::Sizing>,
    kv_page_bytes: &mut u64,
    state_row_bytes: &mut u64,
    max_pages: &mut Option<u64>,
) -> Result<()> {
    if let Some(s) = sizing {
        match wire::Capacity::try_from(s.capacity) {
            Ok(wire::Capacity::KvPages) => {
                *kv_page_bytes = kv_page_bytes
                    .checked_add(s.unit_bytes)
                    .ok_or_else(|| invalid("KV page size overflow"))?;
                *max_pages = Some(max_pages.map_or(s.maximum, |n| n.min(s.maximum)));
            }
            Ok(wire::Capacity::StateRows) => {
                *state_row_bytes = state_row_bytes
                    .checked_add(s.unit_bytes)
                    .ok_or_else(|| invalid("state row size overflow"))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn async_transfers_json(execution: Option<&wire::Execution>) -> Vec<Value> {
    execution
        .map(|e| {
            e.async_transfers
                .iter()
                .map(|c| {
                    json!({
                        "name": c.name,
                        "device_pool": c.device_pool,
                        "control": c.control.as_ref().map(|r| json!({
                            "allocation": r.allocation,
                            "offset": r.offset,
                        })),
                        "control_bytes": c.control_bytes,
                        "device_completions": c.device_completions.as_ref().map(|r| json!({
                            "allocation": r.allocation,
                            "offset": r.offset,
                        })),
                        "completion_slots": c.completion_slots,
                        "ring_capacity": c.ring_capacity,
                        "max_host_pool_bytes": c.max_host_pool_bytes,
                        "alignment": c.alignment,
                        "extent_count": c.extents.len(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn tuning_graphs_json(execution: Option<&wire::Execution>) -> Vec<Value> {
    execution
        .map(|e| {
            e.tuning_graphs
                .iter()
                .map(|g| {
                    json!({
                        "name": g.name,
                        "outputs": g.outputs,
                        "status_buffer": g.status_buffer,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn persistent_workers_json(execution: Option<&wire::Execution>) -> Vec<Value> {
    execution
        .map(|e| {
            e.persistent_workers
                .iter()
                .map(|w| {
                    json!({
                        "graph": w.graph,
                        "worker_sm_count": w.worker_sm_count,
                        "metrics_count": w.metrics_count,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn external_extents_json(extents: &[pwire::ExternalExtentTable]) -> Vec<Value> {
    extents
        .iter()
        .map(|table| {
            let segment_bytes: u64 = table
                .segments
                .iter()
                .filter_map(|use_| use_.slice.as_ref())
                .map(|slice| slice.nbytes)
                .sum();
            let directory_bytes: u64 = table
                .directory
                .as_ref()
                .and_then(|use_| use_.slice.as_ref())
                .map_or(0, |slice| slice.nbytes);
            json!({
                "channel": table.channel,
                "segments": table.segments.len(),
                "segment_bytes": segment_bytes,
                "directory_bytes": directory_bytes,
            })
        })
        .collect()
}

fn device_pools_from_sizing<'a>(
    items: impl Iterator<Item = (&'a str, Option<&'a wire::Sizing>, Option<Memory>)>,
) -> Vec<Value> {
    items
        .filter_map(|(name, sizing, memory)| {
            let sizing = sizing?;
            if wire::Capacity::try_from(sizing.capacity) != Ok(wire::Capacity::DevicePool) {
                return None;
            }
            Some(json!({
                "name": name,
                "unit_bytes": sizing.unit_bytes,
                "maximum": sizing.maximum,
                "max_bytes": sizing.unit_bytes.saturating_mul(sizing.maximum),
                "memory": memory.map_or("UNKNOWN", |m| m.as_str_name()),
            }))
        })
        .collect()
}

pub(super) fn insert_rank_dynamic_metadata<'a>(
    target: &mut Value,
    allocations: impl Iterator<Item = (&'a str, Option<&'a wire::Sizing>, Option<Memory>)>,
    execution: Option<&wire::Execution>,
    external_extents: Option<&[pwire::ExternalExtentTable]>,
) {
    let map = target.as_object_mut().expect("rank JSON must be an object");
    map.insert(
        "device_pools".into(),
        Value::Array(device_pools_from_sizing(allocations)),
    );
    map.insert(
        "async_transfers".into(),
        Value::Array(async_transfers_json(execution)),
    );
    map.insert(
        "tuning_graphs".into(),
        Value::Array(tuning_graphs_json(execution)),
    );
    map.insert(
        "persistent_workers".into(),
        Value::Array(persistent_workers_json(execution)),
    );
    if let Some(extents) = external_extents {
        map.insert(
            "external_extents".into(),
            Value::Array(external_extents_json(extents)),
        );
    }
}

pub(super) fn describe_index(
    index: &wire::ModelIndex,
    options: InspectionOptions,
    rank: Option<usize>,
) -> Result<Value> {
    let contract = index
        .contract
        .as_ref()
        .ok_or_else(|| invalid("model core lacks a typed serving contract"))?;
    let frontend = index
        .frontend
        .as_ref()
        .ok_or_else(|| invalid("model core lacks frontend settings"))?;
    let diffusion_only = contract
        .model_contract
        .as_ref()
        .is_some_and(crate::core::schema::is_diffusion_only_contract);
    let sampling = match index.sampling_defaults.as_ref() {
        Some(sampling) => Some(sampling),
        None if diffusion_only => None,
        None => return Err(invalid("model core lacks sampling defaults")),
    };
    let mut kv_page_bytes = 0u64;
    let mut state_row_bytes = 0u64;
    let mut max_pages = None::<u64>;
    for bundle in &index.ranks {
        for allocation in &bundle.allocations {
            accumulate_sizing(
                allocation.sizing.as_ref(),
                &mut kv_page_bytes,
                &mut state_row_bytes,
                &mut max_pages,
            )?;
        }
    }
    let assets = index
        .assets
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "bytes": a.payload.as_ref().map_or(0, |p| p.nbytes),
                "sha256": a.sha256,
            })
        })
        .collect();
    let ranks = index
        .ranks
        .iter()
        .enumerate()
        .map(|(i, bundle)| rank_json(rank.unwrap_or(i), bundle, options))
        .collect::<Result<Vec<_>>>()?;
    #[allow(deprecated)]
    let rebuild = index.rebuild.as_ref();
    describe_common(
        DescribeSections {
            contract,
            frontend,
            sampling,
            preparation: index.preparation.as_ref(),
            rebuild,
            first_rank_max_active: index
                .ranks
                .first()
                .and_then(|r| r.execution.as_ref())
                .map(|e| e.max_active),
            kv_page_bytes,
            state_row_bytes,
            max_pages,
            assets,
            engram: index.engram.as_ref().map(engram_json),
            ranks,
        },
        options,
    )
}

pub(super) fn external_repositories_json(locations: &pwire::LocationSet) -> Vec<Value> {
    locations
        .external_repositories
        .iter()
        .map(|hint| {
            json!({
                "id": hint.id,
                "repository": hint.repository,
                "commit_sha": hint.commit_sha,
            })
        })
        .collect()
}

/// Describe an authenticated payload-format deployment directly from its verified
/// schema records and decoded rank cores without synthesizing a legacy `ModelIndex`.
pub(super) fn describe_payload(
    core: &pwire::CoreBody,
    deployment: &pwire::DeploymentBody,
    selected_ranks: &[pwire::RankBody],
    cores: &[Core],
    locations: &pwire::LocationSet,
    options: InspectionOptions,
) -> Result<Value> {
    let contract = deployment
        .contract
        .as_ref()
        .ok_or_else(|| invalid("model core lacks a typed serving contract"))?;
    let frontend = core
        .frontend
        .as_ref()
        .ok_or_else(|| invalid("model core lacks frontend settings"))?;
    let diffusion_only = contract
        .model_contract
        .as_ref()
        .is_some_and(crate::core::schema::is_diffusion_only_contract);
    let sampling = match core.sampling_defaults.as_ref() {
        Some(sampling) => Some(sampling),
        None if diffusion_only => None,
        None => return Err(invalid("model core lacks sampling defaults")),
    };
    let mut kv_page_bytes = 0u64;
    let mut state_row_bytes = 0u64;
    let mut max_pages = None::<u64>;
    for rank_core in cores {
        for allocation in &rank_core.allocations {
            accumulate_sizing(
                allocation.sizing.as_ref(),
                &mut kv_page_bytes,
                &mut state_row_bytes,
                &mut max_pages,
            )?;
        }
    }
    let assets = core
        .assets
        .iter()
        .map(|asset| {
            let bytes = asset
                .payload
                .as_ref()
                .and_then(|use_| use_.slice.as_ref())
                .map_or(0, |slice| slice.nbytes);
            let sha256: String = asset.sha256.iter().map(|b| format!("{b:02x}")).collect();
            json!({
                "name": asset.name,
                "bytes": bytes,
                "sha256": sha256,
            })
        })
        .collect();
    let ranks = selected_ranks
        .iter()
        .zip(cores)
        .map(|(body, rank_core)| {
            payload_rank_json(
                &deployment.architecture,
                body,
                rank_core,
                locations,
                options,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    #[allow(deprecated)]
    let rebuild = deployment.rebuild.as_ref();
    let mut document = describe_common(
        DescribeSections {
            contract,
            frontend,
            sampling,
            preparation: deployment.preparation.as_ref(),
            rebuild,
            first_rank_max_active: cores
                .first()
                .and_then(|c| c.execution.as_ref())
                .map(|e| e.max_active),
            kv_page_bytes,
            state_row_bytes,
            max_pages,
            assets,
            engram: deployment
                .engram
                .as_ref()
                .map(|e| payload_engram_json(e, selected_ranks)),
            ranks,
        },
        options,
    )?;
    document["external_repositories"] = json!(external_repositories_json(locations));
    Ok(document)
}

pub(super) fn frontend_json(
    settings: &wire::FrontendSettings,
    contract: Option<&wire::FrontendContract>,
) -> Value {
    let tokenizer = settings.tokenizer.as_ref();
    let special = |token: Option<&String>| token.cloned();
    json!({
        "prompt_encoder": wire::PromptEncoder::try_from(settings.prompt_encoder)
            .map_or("UNKNOWN", |k| k.as_str_name()),
        "template_encoding": wire::TemplateEncoding::try_from(settings.template_encoding)
            .map_or("UNKNOWN", |k| k.as_str_name()),
        "eos_token_ids": settings.eos_token_ids,
        "image_placeholder_token_id": settings.image_placeholder_token_id,
        "tokenizer": {
            "bos_token": special(tokenizer.and_then(|t| t.bos_token.as_ref())),
            "eos_token": special(tokenizer.and_then(|t| t.eos_token.as_ref())),
            "pad_token": special(tokenizer.and_then(|t| t.pad_token.as_ref())),
            "unk_token": special(tokenizer.and_then(|t| t.unk_token.as_ref())),
            "additional_special_tokens": tokenizer
                .and_then(|t| t.additional_special_tokens.as_ref())
                .map_or(0, |list| list.values.len()),
        },
        "tools": contract.and_then(|c| c.tools.as_ref()).map(|t| {
            let mut obj = serde_json::Map::new();
            obj.insert("kind".into(), json!(wire::ToolParserKind::try_from(t.kind).map_or("UNKNOWN", |k| k.as_str_name())));
            obj.insert("wrapping_newlines".into(), json!(t.wrapping_newlines));
            obj.insert("tag_separator".into(), json!(t.tag_separator));
            if !t.open.is_empty() || !t.close.is_empty() {
                obj.insert("open".into(), json!(t.open));
                obj.insert("close".into(), json!(t.close));
            }
            if !t.args_marker.is_empty() {
                obj.insert("args_marker".into(), json!(t.args_marker));
            }
            if !t.call_id_marker.is_empty() {
                obj.insert("call_id_marker".into(), json!(t.call_id_marker));
            }
            serde_json::Value::Object(obj)
        }),
        "reasoning": contract.and_then(|c| c.reasoning.as_ref()).map(|r| json!({
            "kind": wire::ReasoningParserKind::try_from(r.kind).map_or("UNKNOWN", |k| k.as_str_name()),
            "open": r.open,
            "close": r.close,
            "wrapping_newlines": r.wrapping_newlines,
            "terminal_markers": r.terminal_markers,
        })),
        "assistant_marker": contract.map(|c| c.assistant_marker.clone()),
        "message_end_markers": contract.map(|c| c.message_end_markers.clone()),
        "rejected_tokens": contract.map_or(0, |c| c.rejected_tokens.len()),
        "position_dimensions": contract.map_or(0, |c| c.position_dimensions),
        "prefix_boundary": contract.and_then(|c| c.prefix_boundary.as_ref()).map(|b| json!({
            "roles": b.roles,
            "append_role": b.append_role,
            "continue_final_message": b.continue_final_message,
            "minimum_messages": b.minimum_messages,
        })),
    })
}

pub(super) fn vision_json(
    vision: Option<&wire::VisionCapacity>,
    settings: &wire::FrontendSettings,
    context_tokens: Option<u64>,
) -> Value {
    let Some(vision) = vision.filter(|v| v.max_images > 0) else {
        return Value::Null;
    };
    let profile = settings.image.as_ref().and_then(|image| image.profile.as_ref()).map(|profile| {
        use wire::image_settings::Profile;
        match profile {
            Profile::Qwen(c) => json!({"profile": "qwen", "min_pixels": c.min_pixels, "max_pixels": c.max_pixels,
                "position_side": c.position_side, "image_token_id": c.image_token_id, "video_token_id": c.video_token_id}),
            Profile::Mimo(c) => json!({"profile": "mimo", "min_pixels": c.min_pixels, "max_pixels": c.max_pixels}),
            Profile::DeepseekRowMajor(c) => json!({"profile": "deepseek_row_major", "min_pixels": c.min_pixels,
                "max_tokens": c.max_tokens, "max_width_height_ratio": c.max_width_height_ratio}),
            Profile::Deepseek4(_) => json!({"profile": "deepseek4"}),
            Profile::Moonvit(_) => json!({"profile": "moonvit"}),
            Profile::Step(_) => json!({"profile": "step"}),
            Profile::Radio(_) => json!({"profile": "radio"}),
            Profile::PatchMerge(c) => json!({"profile": "patch_merge", "patch_size": c.patch_size,
                "min_pixels": c.min_pixels, "max_pixels": c.max_pixels}),
            Profile::AreaBudget(c) => json!({"profile": "area_budget", "patch_size": c.patch_size,
                "pooling_kernel_size": c.pooling_kernel_size, "max_soft_tokens": c.max_soft_tokens}),
            Profile::MaxSidePatchMerge(c) => json!({"profile": "max_side_patch_merge", "patch_size": c.patch_size,
                "spatial_merge_size": c.spatial_merge_size, "max_image_size": c.max_image_size}),
            Profile::Glm(_) => json!({"profile": "glm"}),
            Profile::PaddedGrid(_) => json!({"profile": "padded_grid"}),
        }
    });
    let mut value = json!({
        "feature_slots": vision.feature_slots,
        "max_image_tokens_per_prompt": context_tokens,
        "max_images": context_tokens,
        "image_feature_window_tokens": vision.features_per_request,
        "patches_per_feature": vision.patches_per_feature,
        "patch_capacities": vision.patch_capacities,
        "image": profile,
    });
    if vision.patch_features != 0 {
        value["patch_features"] = json!(vision.patch_features);
    }
    value
}

fn engram_json(engram: &wire::Engram) -> Value {
    json!({
        "compressed_vocabulary": engram.compressed_vocabulary,
        "pad_token_id": engram.pad_token_id,
        "token_map_entries": engram.token_map.len(),
        "tables": engram.tables.iter().map(|t| json!({
            "layer": t.layer,
            "rows": t.rows,
            "embedding_width": t.embedding_width,
            "encoding": wire::engram_table::Encoding::try_from(t.encoding)
                .map_or("UNKNOWN", |e| e.as_str_name()),
            "weight_bytes": t.weights.as_ref().map_or(0, |s| s.nbytes)
                + t.shards.iter().filter_map(|s| s.weights.as_ref()).map(|s| s.nbytes).sum::<u64>(),
            "scale_bytes": t.scales.as_ref().map_or(0, |s| s.nbytes)
                + t.shards.iter().filter_map(|s| s.scales.as_ref()).map(|s| s.nbytes).sum::<u64>(),
            "shards": t.shards.len(),
        })).collect::<Vec<_>>(),
    })
}

fn rank_json(rank: usize, bundle: &wire::BundleIndex, options: InspectionOptions) -> Result<Value> {
    let bytes = |memory: Memory| -> u64 {
        bundle
            .allocations
            .iter()
            .filter(|a| Memory::try_from(a.memory) == Ok(memory))
            .map(|a| a.nbytes)
            .sum()
    };
    let sized: Vec<Value> = bundle
        .allocations
        .iter()
        .filter_map(|a| {
            let sizing = a.sizing.as_ref()?;
            let mut entry = json!({
                "name": a.name,
                "capacity": wire::Capacity::try_from(sizing.capacity).map_or("UNKNOWN", |c| c.as_str_name()),
                "unit_bytes": sizing.unit_bytes,
                "minimum": sizing.minimum,
                "maximum": sizing.maximum,
                "memory": Memory::try_from(a.memory).map_or("UNKNOWN", |m| m.as_str_name()),
            });
            if sizing.pin_in_device {
                entry["pin_in_device"] = json!(true);
            }
            Some(entry)
        })
        .collect();
    let execution = bundle.execution.as_ref();
    let mut value = json!({
        "rank": rank,
        "architecture": bundle.architecture,
        "device_bytes": bytes(Memory::Device),
        "mapped_host_bytes": bytes(Memory::MappedHost),
        "peer_bytes": bytes(Memory::Peer),
        "allocations": bundle.allocations.len(),
        "capacity_allocations": sized,
        "modules": bundle.modules.len(),
        "functions": bundle.functions.len(),
        "graphs": bundle.graphs.len(),
        "events": bundle.events.len(),
        "abi_version": execution.map_or(0, |e| e.abi_version),
        "max_active": execution.map_or(0, |e| e.max_active),
        "execution_graphs": execution.map(|e| e.graphs.iter().map(|g| json!({
            "name": g.name,
            "kind": g.kind,
            "sampling_mode": g.sampling_mode,
            "batch_capacity": g.batch_capacity,
            "token_capacity": g.token_capacity,
            "packed_tokens": g.packed_tokens(),
            "prefill_capacity": g.prefill_capacity,
            "draft_tokens": g.draft_tokens,
            "verify_tokens": g.verify_tokens,
            "draft_source": wire::DraftSource::try_from(g.draft_source).map_or("UNKNOWN", |d| d.as_str_name()),
            "speculation_enabled": g.speculation_enabled,
            "estimated_duration_ns": g.estimated_duration_ns,
            "node_count": bundle.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.node_count),
            "edge_count": bundle.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.edge_count),
            "min_compute_sms": bundle.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.min_compute_sms),
            "max_cluster_size": bundle.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.max_cluster_size),
        })).collect::<Vec<_>>()).unwrap_or_default(),
        "roce": bundle.roce.as_ref().map(|r| json!({
            "world": r.world, "rank": r.rank, "proxy_abi": r.proxy_abi,
            "region_bytes": r.region_bytes, "varlen_bytes": r.varlen_bytes,
        })),
    });
    insert_rank_dynamic_metadata(
        &mut value,
        bundle.allocations.iter().map(|a| {
            (
                a.name.as_str(),
                a.sizing.as_ref(),
                Memory::try_from(a.memory).ok(),
            )
        }),
        execution,
        None,
    );
    if !options.graphs && !options.all {
        value.as_object_mut().unwrap().remove("execution_graphs");
    }
    value["rebuild_weights"] = match &bundle.rebuild_weights {
        None => Value::Null,
        Some(catalog) if options.all => json!(catalog),
        Some(catalog) => json!({"version": catalog.version, "tensors": catalog.tensors.len(),
            "unavailable": catalog.unavailable.len()}),
    };
    if options.memory_map || options.all {
        value["memory_map"] = json!({
            "allocations": bundle.allocations.iter().map(|a| allocation_json(a, bundle)).collect::<Result<Vec<_>>>()?,
            "reservations": bundle.reservations,
            "buffers": execution.map(|e| &e.buffers),
        });
    }
    if !options.all {
        value
            .as_object_mut()
            .unwrap()
            .remove("capacity_allocations");
    }
    Ok(value)
}

fn allocation_json(a: &wire::Allocation, bundle: &wire::BundleIndex) -> Result<Value> {
    let memory =
        wire::Memory::try_from(a.memory).map_err(|_| invalid("unknown allocation memory kind"))?;
    let virtual_bytes = match &a.sizing {
        Some(s) => {
            if !a.alignment.is_power_of_two() {
                return Err(invalid("invalid allocation alignment"));
            }
            s.unit_bytes
                .checked_mul(s.maximum)
                .and_then(|n| n.checked_add(a.alignment - 1))
                .map(|n| n & !(a.alignment - 1))
                .ok_or_else(|| invalid("allocation extent overflow"))?
        }
        None => a.nbytes,
    };
    let stored_bytes = a.data_spans.iter().try_fold(0u64, |n, s| {
        n.checked_add(s.nbytes)
            .ok_or_else(|| invalid("stored allocation size overflow"))
    })?;
    let sizing = a
        .sizing
        .as_ref()
        .map(|s| -> Result<Value> {
            let capacity = wire::Capacity::try_from(s.capacity)
                .map_err(|_| invalid("unknown allocation capacity"))?;
            let mut entry = json!({
                "capacity": capacity.as_str_name(),
                "unit_bytes": s.unit_bytes,
                "minimum": s.minimum,
                "maximum": s.maximum,
            });
            if s.pin_in_device {
                entry["pin_in_device"] = json!(true);
            }
            Ok(entry)
        })
        .transpose()?;
    Ok(json!({
        "name": a.name, "memory": memory.as_str_name(), "address": a.address,
        "nbytes": a.nbytes, "virtual_bytes": virtual_bytes, "alignment": a.alignment,
        "stored_bytes": stored_bytes, "sizing": sizing, "data_spans": a.data_spans,
        "payload": a.file.as_ref().and_then(|name| bundle.resources.get(name)),
    }))
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn payload_engram_json(engram: &pwire::Engram, selected_ranks: &[pwire::RankBody]) -> Value {
    let slice_bytes = |value: &Option<pwire::PayloadUse>| -> u64 {
        value
            .as_ref()
            .and_then(|use_| use_.slice.as_ref())
            .map_or(0, |slice| slice.nbytes)
    };
    json!({
        "compressed_vocabulary": engram.compressed_vocabulary,
        "pad_token_id": engram.pad_token_id,
        "token_map_entries": engram.token_map.len(),
        "tables": engram.tables.iter().map(|t| {
            let owned_weight: u64 = t
                .shards
                .iter()
                .filter(|shard| selected_ranks.iter().any(|rank| rank.rank == shard.rank))
                .map(|shard| slice_bytes(&shard.weights))
                .sum();
            let owned_scale: u64 = t
                .shards
                .iter()
                .filter(|shard| selected_ranks.iter().any(|rank| rank.rank == shard.rank))
                .map(|shard| slice_bytes(&shard.scales))
                .sum();
            json!({
                "layer": t.layer,
                "rows": t.rows,
                "embedding_width": t.embedding_width,
                "encoding": wire::engram_table::Encoding::try_from(t.encoding)
                    .map_or("UNKNOWN", |e| e.as_str_name()),
                "weight_bytes": slice_bytes(&t.weights) + owned_weight,
                "scale_bytes": slice_bytes(&t.scales) + owned_scale,
                "shards": t.shards.len(),
            })
        }).collect::<Vec<_>>(),
    })
}

fn initializer_spans(body: &pwire::RankBody) -> BTreeMap<String, Vec<wire::Span>> {
    let mut spans: BTreeMap<String, Vec<wire::Span>> = Default::default();
    for initializer in &body.initializers {
        let Some(slice) = initializer
            .source
            .as_ref()
            .and_then(|use_| use_.slice.as_ref())
        else {
            continue;
        };
        if slice.nbytes == 0 {
            continue;
        }
        spans
            .entry(initializer.allocation.clone())
            .or_default()
            .push(wire::Span {
                offset: initializer.destination_offset,
                nbytes: slice.nbytes,
                filename: String::new(),
            });
    }
    spans
}

fn initializer_detail(body: &pwire::RankBody, locations: &pwire::LocationSet) -> Vec<Value> {
    let placed: BTreeMap<&[u8], (&str, &str, u32)> = locations
        .locations
        .iter()
        .map(|location| {
            (
                location.payload_id.as_slice(),
                (
                    location.file.as_str(),
                    location.tensor.as_str(),
                    location.external_repository_id,
                ),
            )
        })
        .collect();
    let mut detail = Vec::new();
    for initializer in &body.initializers {
        let Some(slice) = initializer
            .source
            .as_ref()
            .and_then(|use_| use_.slice.as_ref())
        else {
            continue;
        };
        if slice.nbytes == 0 {
            continue;
        }
        let (file, tensor, external_repository_id) = placed
            .get(slice.payload_id.as_slice())
            .copied()
            .unwrap_or(("", "", 0));
        detail.push(json!({
            "allocation": initializer.allocation,
            "destination_offset": initializer.destination_offset,
            "payload_id": hex_bytes(&slice.payload_id),
            "source_offset": slice.offset,
            "nbytes": slice.nbytes,
            "file": file,
            "tensor": tensor,
            "external_repository_id": external_repository_id,
        }));
    }
    detail
}

fn strided_initializer_detail(
    body: &pwire::RankBody,
    locations: &pwire::LocationSet,
) -> Vec<Value> {
    let placed: BTreeMap<&[u8], (&str, &str, u32)> = locations
        .locations
        .iter()
        .map(|location| {
            (
                location.payload_id.as_slice(),
                (
                    location.file.as_str(),
                    location.tensor.as_str(),
                    location.external_repository_id,
                ),
            )
        })
        .collect();
    body.strided_initializers
        .iter()
        .filter_map(|init| {
            let slice = init.source.as_ref().and_then(|use_| use_.slice.as_ref())?;
            let (file, tensor, external_repository_id) = placed
                .get(slice.payload_id.as_slice())
                .copied()
                .unwrap_or(("", "", 0));
            Some(json!({
                "payload_id": hex_bytes(&slice.payload_id),
                "source_offset": slice.offset,
                "source_nbytes": slice.nbytes,
                "record_stride": init.record_stride,
                "record_count": init.record_count,
                "file": file,
                "tensor": tensor,
                "external_repository_id": external_repository_id,
                "fields": init.fields.iter().map(|field| json!({
                    "allocation": field.allocation,
                    "destination_offset": field.destination_offset,
                    "destination_stride": field.destination_stride,
                    "source_offset": field.source_offset,
                    "nbytes": field.nbytes,
                    "inner_count": field.inner_count,
                    "inner_source_stride": field.inner_source_stride,
                    "inner_destination_stride": field.inner_destination_stride,
                })).collect::<Vec<_>>(),
            }))
        })
        .collect()
}

pub(super) fn payload_rebuild_weights_json(
    body: &pwire::RankBody,
    options: InspectionOptions,
) -> Result<Value> {
    let Some(catalog) = crate::core::prepared_weights::catalog(body)? else {
        return Ok(Value::Null);
    };
    if options.all {
        Ok(json!(catalog.as_ref()))
    } else {
        Ok(json!({
            "version": catalog.version,
            "tensors": catalog.views.len(),
            "unavailable": catalog.unavailable.len(),
        }))
    }
}

fn core_memory_wire(memory: CoreMemory) -> Memory {
    match memory {
        CoreMemory::Device => Memory::Device,
        CoreMemory::MappedHost => Memory::MappedHost,
        CoreMemory::Peer => Memory::Peer,
    }
}

fn payload_rank_json(
    architecture: &[i32],
    body: &pwire::RankBody,
    core: &Core,
    locations: &pwire::LocationSet,
    options: InspectionOptions,
) -> Result<Value> {
    let bytes = |memory: Memory| -> u64 {
        core.allocations
            .iter()
            .filter(|a| core_memory_wire(a.memory) == memory)
            .map(|a| a.nbytes as u64)
            .sum()
    };
    let sized: Vec<Value> = core
        .allocations
        .iter()
        .filter_map(|a| {
            let sizing = a.sizing.as_ref()?;
            let mut entry = json!({
                "name": a.name,
                "capacity": wire::Capacity::try_from(sizing.capacity).map_or("UNKNOWN", |c| c.as_str_name()),
                "unit_bytes": sizing.unit_bytes,
                "minimum": sizing.minimum,
                "maximum": sizing.maximum,
                "memory": core_memory_wire(a.memory).as_str_name(),
            });
            if sizing.pin_in_device {
                entry["pin_in_device"] = json!(true);
            }
            Some(entry)
        })
        .collect();
    let rebuild_weights = payload_rebuild_weights_json(body, options)?;
    let execution = core.execution.as_ref();
    let mut value = json!({
        "rank": body.rank,
        "architecture": architecture,
        "device_bytes": bytes(Memory::Device),
        "mapped_host_bytes": bytes(Memory::MappedHost),
        "peer_bytes": bytes(Memory::Peer),
        "allocations": core.allocations.len(),
        "capacity_allocations": sized,
        "modules": core.modules.len(),
        "functions": core.functions.len(),
        "graphs": core.graphs.len(),
        "events": core.events.len(),
        "abi_version": execution.map_or(0, |e| e.abi_version),
        "max_active": execution.map_or(0, |e| e.max_active),
        "execution_graphs": execution.map(|e| e.graphs.iter().map(|g| json!({
            "name": g.name,
            "kind": g.kind,
            "sampling_mode": g.sampling_mode,
            "batch_capacity": g.batch_capacity,
            "token_capacity": g.token_capacity,
            "packed_tokens": g.packed_tokens(),
            "prefill_capacity": g.prefill_capacity,
            "draft_tokens": g.draft_tokens,
            "verify_tokens": g.verify_tokens,
            "draft_source": wire::DraftSource::try_from(g.draft_source).map_or("UNKNOWN", |d| d.as_str_name()),
            "speculation_enabled": g.speculation_enabled,
            "estimated_duration_ns": g.estimated_duration_ns,
            "node_count": core.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.node_count as u64),
            "edge_count": core.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.edge_count as u64),
            "min_compute_sms": core.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.min_compute_sms),
            "max_cluster_size": core.graphs.iter().find(|graph| graph.name == g.name).map(|graph| graph.max_cluster_size),
        })).collect::<Vec<_>>()).unwrap_or_default(),
        "roce": body.roce.as_ref().map(|r| json!({
            "world": r.world, "rank": r.rank, "proxy_abi": r.proxy_abi,
            "region_bytes": r.region_bytes, "varlen_bytes": r.varlen_bytes,
        })),
        "rebuild_weights": rebuild_weights,
    });
    insert_rank_dynamic_metadata(
        &mut value,
        core.allocations.iter().map(|a| {
            (
                a.name.as_str(),
                a.sizing.as_ref(),
                Some(core_memory_wire(a.memory)),
            )
        }),
        execution,
        Some(&body.external_extents),
    );
    if !options.graphs && !options.all {
        value.as_object_mut().unwrap().remove("execution_graphs");
    }
    if options.memory_map || options.all {
        let spans = initializer_spans(body);
        let allocations = core
            .allocations
            .iter()
            .map(|a| {
                let data_spans = spans.get(&a.name).map(Vec::as_slice).unwrap_or(&[]);
                payload_allocation_json(a, core, data_spans)
            })
            .collect::<Result<Vec<_>>>()?;
        let reservations: Vec<wire::Reservation> = core
            .reservations
            .iter()
            .map(|r| wire::Reservation {
                address: r.address,
                nbytes: r.nbytes as u64,
            })
            .collect();
        value["memory_map"] = json!({
            "allocations": allocations,
            "reservations": reservations,
            "buffers": execution.map(|e| &e.buffers),
            "initializers": initializer_detail(body, locations),
            "strided_initializers": strided_initializer_detail(body, locations),
        });
    }
    if !options.all {
        value
            .as_object_mut()
            .unwrap()
            .remove("capacity_allocations");
    }
    Ok(value)
}

fn payload_allocation_json(
    a: &super::format::Allocation,
    core: &Core,
    data_spans: &[wire::Span],
) -> Result<Value> {
    let memory = core_memory_wire(a.memory);
    let nbytes = a.nbytes as u64;
    let alignment = a.alignment as u64;
    let virtual_bytes = match &a.sizing {
        Some(s) => {
            if !alignment.is_power_of_two() {
                return Err(invalid("invalid allocation alignment"));
            }
            s.unit_bytes
                .checked_mul(s.maximum)
                .and_then(|n| n.checked_add(alignment - 1))
                .map(|n| n & !(alignment - 1))
                .ok_or_else(|| invalid("allocation extent overflow"))?
        }
        None => nbytes,
    };
    let stored_bytes = data_spans
        .iter()
        .try_fold(0u64, |n, s| {
            n.checked_add(s.nbytes)
                .ok_or_else(|| invalid("stored allocation size overflow"))
        })?
        .checked_add(core.strided_destination_bytes(&a.name) as u64)
        .ok_or_else(|| invalid("stored allocation size overflow"))?;
    let sizing = a
        .sizing
        .as_ref()
        .map(|s| -> Result<Value> {
            let capacity = wire::Capacity::try_from(s.capacity)
                .map_err(|_| invalid("unknown allocation capacity"))?;
            let mut entry = json!({
                "capacity": capacity.as_str_name(),
                "unit_bytes": s.unit_bytes,
                "minimum": s.minimum,
                "maximum": s.maximum,
            });
            if s.pin_in_device {
                entry["pin_in_device"] = json!(true);
            }
            Ok(entry)
        })
        .transpose()?;
    Ok(json!({
        "name": a.name,
        "memory": memory.as_str_name(),
        "address": a.address,
        "nbytes": nbytes,
        "virtual_bytes": virtual_bytes,
        "alignment": alignment,
        "stored_bytes": stored_bytes,
        "sizing": sizing,
        "data_spans": data_spans,
        "payload": a.file.as_ref().and_then(|name| core.resources.get(name)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    #[allow(deprecated)]
    fn serialized_cores_without_rebuild_metadata_keep_serving_descriptions() {
        // Version 4, one empty rank, empty sampling/frontend messages, and a typed
        // serving contract with an empty model contract; no rebuild fields on wire.
        let bytes = [8, 4, 18, 0, 58, 0, 66, 0, 82, 2, 26, 0];
        let mut index = wire::ModelIndex::decode(bytes.as_slice()).unwrap();
        let before = describe_index(&index, InspectionOptions::default(), None).unwrap();
        assert!(before["preparation"].is_null());
        assert!(before["rebuild"].is_null());
        assert!(before["ranks"][0]["rebuild_weights"].is_null());
        // Serving metadata remains usable even if preparation requires an importer
        // for a catalog version this runtime does not interpret.
        index.rebuild = Some(wire::RebuildManifest {
            version: 99,
            ..Default::default()
        });
        index.ranks[0].rebuild_weights = Some(wire::RebuildWeights {
            version: 99,
            ..Default::default()
        });
        let after = describe_index(&index, InspectionOptions::default(), None).unwrap();
        assert_eq!(before["model"], after["model"]);
        assert_eq!(before["cache"], after["cache"]);
        assert!(after["preparation"].is_null());
        assert_eq!(after["rebuild"]["version"], 99);
        assert_eq!(after["ranks"][0]["rebuild_weights"]["version"], 99);

        // New cores populate `preparation` and leave deprecated `rebuild` null.
        index.rebuild = None;
        index.preparation = Some(wire::PreparationManifest {
            version: 99,
            recipe: "fixture".into(),
            reproduction_args: vec!["ignition".into(), "export".into(), "org/model".into()],
            parameters: vec![wire::PreparationParameter {
                key: "row_shard_prefill".into(),
                scope: wire::PreparationParameterScope::Deployment as i32,
                value: Some(wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::BoolValue(true)),
                }),
            }],
            ..Default::default()
        });
        let modern = describe_index(&index, InspectionOptions::default(), None).unwrap();
        assert_eq!(before["model"], modern["model"]);
        assert!(modern["rebuild"].is_null());
        assert_eq!(modern["preparation"]["version"], 99);
        assert_eq!(modern["preparation"]["recipe"], "fixture");
        assert_eq!(
            modern["preparation"]["parameters"],
            json!([{"key": "row_shard_prefill", "scope": "deployment", "value": true}])
        );
    }

    #[test]
    #[allow(deprecated)]
    fn rebuild_metadata_without_a_chain_field_describes_its_recorded_shape() {
        // Field 22 (`roce_chain`) is absent from rebuild metadata serialized without it; such a
        // ring core keeps its ring shape and reads as not a chain.
        let ring = wire::RebuildManifest {
            version: 1,
            roce_ring: true,
            ..Default::default()
        }
        .encode_to_vec();
        let decoded = wire::RebuildManifest::decode(ring.as_slice()).unwrap();
        assert!(decoded.roce_ring && !decoded.roce_chain);
        // The same minimal serving index as the test above, with the ring's rebuild metadata.
        let bytes = [8, 4, 18, 0, 58, 0, 66, 0, 82, 2, 26, 0];
        let mut index = wire::ModelIndex::decode(bytes.as_slice()).unwrap();
        index.rebuild = Some(decoded);
        let described = describe_index(&index, InspectionOptions::default(), None).unwrap();
        assert_eq!(described["rebuild"]["roce_ring"], true);
        assert_eq!(described["rebuild"]["roce_chain"], false);
    }

    #[test]
    fn summary_and_detail_sections_preserve_optional_values_and_selected_ranks() {
        let index = wire::ModelIndex {
            contract: Some(wire::ServingContract {
                model_contract: Some(wire::ModelContract::default()),
                max_new_tokens: Some(0),
                ..Default::default()
            }),
            sampling_defaults: Some(wire::DefaultSamplingParameters {
                seed: Some(u64::MAX),
                temperature: Some(1.),
                ranges: Some(wire::SamplingRanges {
                    presence_penalty: Some(wire::SamplingFloatRange {
                        min: Some(0.),
                        max: Some(2.),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            frontend: Some(wire::FrontendSettings::default()),
            ranks: vec![wire::BundleIndex {
                execution: Some(wire::Execution {
                    max_active: 4,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let summary = describe_index(&index, InspectionOptions::default(), Some(3)).unwrap();
        assert_eq!(summary["model"]["max_active"], 4);
        assert_eq!(summary["model"]["max_new_tokens"], 0);
        assert_eq!(summary["sampling_defaults"]["seed"], u64::MAX);
        assert_eq!(
            summary["sampling_defaults"]["ranges"]["presence_penalty"]["min"],
            0.
        );
        assert_eq!(summary["ranks"][0]["rank"], 3);
        assert!(summary["sampling_defaults"]["top_p"].is_null());
        for key in [
            "contract",
            "frontend",
            "assets",
            "engram",
            "graph_contracts",
        ] {
            assert!(summary.get(key).is_none(), "{key}");
        }
        for key in ["execution_graphs", "memory_map", "capacity_allocations"] {
            assert!(summary["ranks"][0].get(key).is_none(), "{key}");
        }
        for options in [
            InspectionOptions {
                graphs: true,
                ..Default::default()
            },
            InspectionOptions {
                memory_map: true,
                ..Default::default()
            },
            InspectionOptions {
                frontend: true,
                ..Default::default()
            },
            InspectionOptions {
                all: true,
                ..Default::default()
            },
        ] {
            let detail = describe_index(&index, options, Some(3)).unwrap();
            assert_eq!(
                detail.get("frontend").is_some(),
                options.frontend || options.all
            );
            assert_eq!(detail.get("contract").is_some(), options.all);
            assert_eq!(
                detail["ranks"][0].get("execution_graphs").is_some(),
                options.graphs || options.all
            );
            assert_eq!(
                detail["ranks"][0].get("memory_map").is_some(),
                options.memory_map || options.all
            );
        }
    }

    #[test]
    fn rank_bytes_split_by_memory_kind_and_graphs_report_packed_tokens() {
        let allocation = |name: &str, nbytes: u64, memory: Memory, sizing: Option<wire::Sizing>| {
            wire::Allocation {
                name: name.into(),
                nbytes,
                alignment: 256,
                file: None,
                data_spans: vec![],
                relocations: vec![],
                address: None,
                memory: memory as i32,
                sizing,
            }
        };
        let bundle = wire::BundleIndex {
            architecture: vec![10, 3],
            allocations: vec![
                allocation("weights", 1 << 30, Memory::Device, None),
                allocation(
                    "kv",
                    1 << 20,
                    Memory::Device,
                    Some(wire::Sizing {
                        capacity: wire::Capacity::KvPages as i32,
                        unit_bytes: 4096,
                        minimum: 0,
                        maximum: 1000,
                        pin_in_device: false,
                    }),
                ),
                allocation("host", 1 << 10, Memory::MappedHost, None),
                allocation("peer", 1 << 8, Memory::Peer, None),
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(wire::Execution {
                tuning_graphs: vec![],
                persistent_workers: vec![],
                async_transfers: vec![],
                grammar_delivery: None,
                abi_version: 9,
                completion_token_capacity: 0,
                max_active: 32,
                input_frame_bytes: 0,
                buffers: vec![],
                graphs: vec![wire::ExecutionGraph {
                    tuned_bindings: vec![],
                    confidence_width: 0,
                    name: "decode_b32".into(),
                    kind: "decode".into(),
                    sampling_mode: "sample".into(),
                    batch_capacity: 32,
                    token_capacity: 1,
                    input_bindings: vec![],
                    draft_tokens: None,
                    verify_tokens: None,
                    draft_source: wire::DraftSource::NoDraft as i32,
                    speculation_enabled: Some(false),
                    estimated_duration_ns: 0,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    output_bindings: vec![],
                    grammar_delivery: false,
                }],
            }),
            context: None,
            resources: Default::default(),
            events: vec![],
            roce: None,
            rebuild_weights: None,
        };
        let value = rank_json(
            2,
            &bundle,
            InspectionOptions {
                all: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(value["rank"], 2);
        assert_eq!(value["architecture"], json!([10, 3]));
        assert_eq!(value["device_bytes"], (1u64 << 30) + (1 << 20));
        assert_eq!(value["mapped_host_bytes"], 1 << 10);
        assert_eq!(value["peer_bytes"], 1 << 8);
        assert_eq!(value["capacity_allocations"][0]["capacity"], "KV_PAGES");
        assert_eq!(value["capacity_allocations"][0]["unit_bytes"], 4096);
        assert!(value["capacity_allocations"][0].get("pin_in_device").is_none());
        let kv_mm = value["memory_map"]["allocations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"] == "kv")
            .unwrap();
        assert!(kv_mm["sizing"].get("pin_in_device").is_none());

        // When pin_in_device is true, both capacity_allocations and memory_map.allocations[].sizing emit it.
        let mut pinned_bundle = bundle.clone();
        pinned_bundle.allocations[1]
            .sizing
            .as_mut()
            .unwrap()
            .pin_in_device = true;
        let pinned_val = rank_json(
            2,
            &pinned_bundle,
            InspectionOptions {
                all: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(pinned_val["capacity_allocations"][0]["pin_in_device"], true);
        let pinned_mm = pinned_val["memory_map"]["allocations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"] == "kv")
            .unwrap();
        assert_eq!(pinned_mm["sizing"]["pin_in_device"], true);
        assert_eq!(value["execution_graphs"][0]["packed_tokens"], 32);
        assert_eq!(value["execution_graphs"][0]["draft_source"], "NO_DRAFT");
        assert_eq!(value["abi_version"], 9);
    }

    #[test]
    fn vision_is_null_without_images_and_names_the_profile_with_them() {
        let settings = wire::FrontendSettings {
            tokenizer: None,
            image: Some(wire::ImageSettings {
                profile: Some(wire::image_settings::Profile::Deepseek4(wire::Empty {})),
            }),
            eos_token_ids: vec![1],
            template_encoding: 0,
            prompt_encoder: wire::PromptEncoder::DeepseekV41 as i32,
            image_placeholder_token_id: Some(7),
        };
        let disabled = wire::VisionCapacity {
            feature_slots: 0,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: vec![],
            patch_features: 0,
        };
        assert_eq!(
            vision_json(Some(&disabled), &settings, Some(131072)),
            Value::Null
        );
        let enabled = wire::VisionCapacity {
            feature_slots: 4,
            features_per_request: 4096,
            max_images: 4096,
            patches_per_feature: 9,
            patch_capacities: vec![3456],
            patch_features: 0,
        };
        let value = vision_json(Some(&enabled), &settings, Some(131072));
        assert_eq!(value["max_image_tokens_per_prompt"], 131072);
        assert_eq!(value["max_images"], 131072);
        assert_eq!(value["image_feature_window_tokens"], 4096);
        let absent_context = vision_json(Some(&enabled), &settings, None);
        assert!(absent_context["max_image_tokens_per_prompt"].is_null());
        assert!(absent_context["max_images"].is_null());
        assert_eq!(absent_context["image_feature_window_tokens"], 4096);
        let index = wire::ModelIndex {
            contract: Some(wire::ServingContract {
                model_contract: Some(wire::ModelContract {
                    vision: Some(enabled),
                    ..Default::default()
                }),
                max_sequence_tokens: 131072,
                ..Default::default()
            }),
            frontend: Some(settings.clone()),
            sampling_defaults: Some(Default::default()),
            ..Default::default()
        };
        let inspected = describe_index(
            &index,
            InspectionOptions {
                frontend: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(inspected["vision"]["max_image_tokens_per_prompt"], 131072);
        assert_eq!(inspected["vision"]["image_feature_window_tokens"], 4096);
        assert_eq!(value["image"]["profile"], "deepseek4");
        let frontend = frontend_json(&settings, None);
        assert_eq!(frontend["prompt_encoder"], "DEEPSEEK_V41");
        assert_eq!(frontend["image_placeholder_token_id"], 7);
        assert!(frontend["tools"].is_null());
    }

    #[test]
    fn describe_exposes_device_pool_async_transfers_tuning_graphs_and_external_extents() {
        let index = wire::ModelIndex {
            contract: Some(wire::ServingContract {
                model_contract: Some(wire::ModelContract::default()),
                ..Default::default()
            }),
            frontend: Some(wire::FrontendSettings::default()),
            sampling_defaults: Some(wire::DefaultSamplingParameters::default()),
            ranks: vec![wire::BundleIndex {
                allocations: vec![
                    wire::Allocation {
                        name: "tiered_moe_device_pool".into(),
                        nbytes: 128 * 4096,
                        alignment: 4096,
                        file: None,
                        data_spans: vec![],
                        relocations: vec![],
                        address: Some(0x8000_0000_0000),
                        memory: Memory::Device as i32,
                        sizing: Some(wire::Sizing {
                            capacity: wire::Capacity::DevicePool as i32,
                            unit_bytes: 2_752_512,
                            maximum: 24_576,
                            minimum: 0,
                            pin_in_device: false,
                        }),
                    },
                    wire::Allocation {
                        name: "aux_device_pool".into(),
                        nbytes: 4096,
                        alignment: 4096,
                        file: None,
                        data_spans: vec![],
                        relocations: vec![],
                        address: Some(0x9000_0000_0000),
                        memory: Memory::Device as i32,
                        sizing: Some(wire::Sizing {
                            capacity: wire::Capacity::DevicePool as i32,
                            unit_bytes: 1_048_576,
                            maximum: 1_024,
                            minimum: 0,
                            pin_in_device: false,
                        }),
                    },
                ],
                execution: Some(wire::Execution {
                    abi_version: 9,
                    max_active: 4,
                    tuning_graphs: vec![wire::TuningGraph {
                        name: "tiered_moe_init".into(),
                        outputs: vec!["tiered_moe_dir_meta".into()],
                        status_buffer: "tiered_moe_init_status".into(),
                    }],
                    persistent_workers: vec![wire::PersistentWorker {
                        worker_sm_count: 2,
                        graph: "worker_graph".into(),
                        stop_flag: None,
                        metrics: None,
                        metrics_count: 8,
                    }],
                    async_transfers: vec![wire::AsyncTransfer {
                        name: "tiered_moe".into(),
                        device_pool: "tiered_moe_device_pool".into(),
                        control: Some(wire::Reference {
                            allocation: "tiered_moe_control".into(),
                            offset: 0,
                        }),
                        control_bytes: 131_328,
                        device_completions: Some(wire::Reference {
                            allocation: "tiered_moe_device_completions".into(),
                            offset: 0,
                        }),
                        completion_slots: 8192,
                        ring_capacity: 1024,
                        max_host_pool_bytes: 67_645_734_912,
                        alignment: 4096,
                        extents: vec![],
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };

        let summary = describe_index(&index, InspectionOptions::default(), None).unwrap();
        for key in [
            "device_pool_unit_bytes",
            "device_pool_max_units",
            "device_pool_max_bytes",
        ] {
            assert!(summary["cache"].get(key).is_none(), "{key}");
        }
        let rank0 = &summary["ranks"][0];
        assert_eq!(rank0["device_pools"].as_array().unwrap().len(), 2);
        assert_eq!(rank0["device_pools"][0]["name"], "tiered_moe_device_pool");
        assert_eq!(rank0["device_pools"][0]["unit_bytes"], 2_752_512);
        assert_eq!(rank0["device_pools"][0]["maximum"], 24_576);
        assert_eq!(
            rank0["device_pools"][0]["max_bytes"],
            2_752_512u64 * 24_576
        );
        assert_eq!(rank0["device_pools"][0]["memory"], "DEVICE");
        assert_eq!(rank0["device_pools"][1]["name"], "aux_device_pool");
        assert_eq!(rank0["device_pools"][1]["unit_bytes"], 1_048_576);
        assert_eq!(rank0["device_pools"][1]["maximum"], 1_024);
        assert_eq!(rank0["device_pools"][1]["max_bytes"], 1_048_576u64 * 1_024);
        assert_eq!(rank0["async_transfers"][0]["name"], "tiered_moe");
        assert_eq!(rank0["async_transfers"][0]["ring_capacity"], 1024);
        assert_eq!(rank0["async_transfers"][0]["completion_slots"], 8192);
        assert_eq!(rank0["tuning_graphs"][0]["name"], "tiered_moe_init");
        assert_eq!(rank0["persistent_workers"][0]["graph"], "worker_graph");
        assert_eq!(rank0["persistent_workers"][0]["worker_sm_count"], 2);
        assert!(rank0.get("external_extents").is_none());

        let extents = vec![pwire::ExternalExtentTable {
            channel: "tiered_moe".into(),
            directory: Some(pwire::PayloadUse {
                slice: Some(pwire::PayloadSlice {
                    payload_id: vec![1; 32],
                    offset: 0,
                    nbytes: 589_824,
                }),
                ..Default::default()
            }),
            segments: vec![
                pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: vec![2; 32],
                        offset: 0,
                        nbytes: 4_294_967_296,
                    }),
                    ..Default::default()
                },
                pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: vec![3; 32],
                        offset: 0,
                        nbytes: 1_073_741_824,
                    }),
                    ..Default::default()
                },
            ],
        }];
        let ext_json = external_extents_json(&extents);
        assert_eq!(ext_json[0]["channel"], "tiered_moe");
        assert_eq!(ext_json[0]["segments"], 2);
        assert_eq!(ext_json[0]["segment_bytes"], 5_368_709_120u64);
        assert_eq!(ext_json[0]["directory_bytes"], 589_824u64);
    }

    #[test]
    fn payload_and_logical_inspection_report_matching_rebuild_weights_counts() {
        let make_view = |index: usize, offset: u64| pwire::PreparedWeightView {
            name: format!("model.layers.{index}.mlp.weight.repeated_name_for_compression"),
            group: "mlp.weights.shared_group".into(),
            dtype: "float32".into(),
            element_bytes: 4,
            shape: vec![4],
            stride: vec![1],
            layout_type: "torch.Tensor".into(),
            allocation: 0,
            offset,
            nbytes: 16,
            packing: None,
            sources: vec![],
            padding: vec![],
            statistics_domain: String::new(),
        };
        let make_tensor = |index: usize, offset: u64| wire::RebuildTensor {
            name: format!("model.layers.{index}.mlp.weight.repeated_name_for_compression"),
            dtype: "float32".into(),
            element_bytes: 4,
            shape: vec![4],
            stride: vec![1],
            layout_type: "torch.Tensor".into(),
            storage: Some(wire::Reference {
                allocation: "weights".into(),
                offset,
            }),
        };

        // Rank 0: inline catalog (2 tensors, 1 unavailable).
        let rank0_views = vec![make_view(0, 0), make_view(1, 16)];
        let rank0_unavailable = vec!["scratch.0".into()];
        // Rank 1: zstd-compacted catalog (12 tensors, 2 unavailable) to exercise decompression.
        let rank1_views: Vec<_> = (0..12).map(|i| make_view(i, (i as u64) * 16)).collect();
        let rank1_unavailable = vec!["scratch.1".into(), "scratch.2".into()];
        // Rank 2: empty catalog (0 tensors, 0 unavailable) with unfamiliar future version.
        // Rank 3: absent catalog (null).

        let make_logical_bundle = |rebuild_weights| wire::BundleIndex {
            architecture: vec![12, 0],
            allocations: vec![wire::Allocation {
                name: "weights".into(),
                nbytes: 4096,
                alignment: 256,
                memory: Memory::Device as i32,
                ..Default::default()
            }],
            rebuild_weights,
            ..Default::default()
        };
        let logical_index = wire::ModelIndex {
            contract: Some(wire::ServingContract {
                model_contract: Some(wire::ModelContract::default()),
                ..Default::default()
            }),
            frontend: Some(wire::FrontendSettings::default()),
            sampling_defaults: Some(wire::DefaultSamplingParameters::default()),
            ranks: vec![
                make_logical_bundle(Some(wire::RebuildWeights {
                    version: 1,
                    tensors: vec![make_tensor(0, 0), make_tensor(1, 16)],
                    unavailable: rank0_unavailable.clone(),
                })),
                make_logical_bundle(Some(wire::RebuildWeights {
                    version: 1,
                    tensors: (0..12).map(|i| make_tensor(i, (i as u64) * 16)).collect(),
                    unavailable: rank1_unavailable.clone(),
                })),
                make_logical_bundle(Some(wire::RebuildWeights {
                    version: 99,
                    tensors: vec![],
                    unavailable: vec![],
                })),
                make_logical_bundle(None),
            ],
            ..Default::default()
        };

        let make_payload_rank = |rank: u32, prepared_weights| pwire::RankBody {
            rank,
            deployment_id: "sm120-tp4".into(),
            allocations: vec![pwire::Allocation {
                name: "weights".into(),
                nbytes: 4096,
                alignment: 256,
                memory: Memory::Device as i32,
                ..Default::default()
            }],
            prepared_weights,
            ..Default::default()
        };
        let rank0 = make_payload_rank(
            0,
            Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: rank0_views,
                unavailable: rank0_unavailable.clone(),
            }),
        );
        let mut rank1 = make_payload_rank(
            1,
            Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: rank1_views,
                unavailable: rank1_unavailable.clone(),
            }),
        );
        crate::core::prepared_weights::compact(&mut rank1).unwrap();
        assert!(rank1.prepared_weights.is_none());
        assert!(rank1.compressed_prepared_weights.is_some());
        let rank2 = make_payload_rank(
            2,
            Some(pwire::PreparedWeightCatalog {
                version: 99,
                views: vec![],
                unavailable: vec![],
            }),
        );
        let rank3 = make_payload_rank(3, None);

        let payload_core = pwire::CoreBody {
            format_version: 1,
            frontend: Some(wire::FrontendSettings::default()),
            sampling_defaults: Some(wire::DefaultSamplingParameters::default()),
            ..Default::default()
        };
        let deployment = pwire::DeploymentBody {
            deployment_id: "sm120-tp4".into(),
            architecture: vec![12, 0],
            tensor_parallel: 4,
            contract: logical_index.contract.clone(),
            ..Default::default()
        };
        let dummy_core = || Core {
            resources: Default::default(),
            architecture: [12, 0],
            allocations: vec![crate::runtime_core::format::Allocation {
                name: "weights".into(),
                nbytes: 4096,
                alignment: 256,
                file: None,
                data_spans: vec![],
                relocations: vec![],
                address: None,
                memory: CoreMemory::Device,
                sizing: None,
                sources: vec![],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: crate::runtime_core::format::Context::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };
        let payload_ranks = [rank0, rank1, rank2, rank3];
        let cores = [dummy_core(), dummy_core(), dummy_core(), dummy_core()];
        let locations = pwire::LocationSet::default();

        // Default inspection: exact parity across all four ranks.
        let logical_summary =
            describe_index(&logical_index, InspectionOptions::default(), None).unwrap();
        let payload_summary = describe_payload(
            &payload_core,
            &deployment,
            &payload_ranks,
            &cores,
            &locations,
            InspectionOptions::default(),
        )
        .unwrap();
        for rank in 0..4 {
            assert_eq!(
                payload_summary["ranks"][rank]["rebuild_weights"],
                logical_summary["ranks"][rank]["rebuild_weights"],
                "rank {rank} rebuild_weights summary mismatch"
            );
        }
        assert_eq!(
            payload_summary["ranks"][0]["rebuild_weights"],
            json!({"version": 1, "tensors": 2, "unavailable": 1})
        );
        assert_eq!(
            payload_summary["ranks"][1]["rebuild_weights"],
            json!({"version": 1, "tensors": 12, "unavailable": 2})
        );
        assert_eq!(
            payload_summary["ranks"][2]["rebuild_weights"],
            json!({"version": 99, "tensors": 0, "unavailable": 0})
        );
        assert!(payload_summary["ranks"][3]["rebuild_weights"].is_null());

        // --all inspection: full PreparedWeightCatalog for inline and compressed ranks.
        let payload_all = describe_payload(
            &payload_core,
            &deployment,
            &payload_ranks,
            &cores,
            &locations,
            InspectionOptions {
                all: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(payload_all["ranks"][0]["rebuild_weights"]["version"], 1);
        assert_eq!(
            payload_all["ranks"][0]["rebuild_weights"]["views"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            payload_all["ranks"][0]["rebuild_weights"]["unavailable"],
            json!(["scratch.0"])
        );
        assert_eq!(payload_all["ranks"][1]["rebuild_weights"]["version"], 1);
        assert_eq!(
            payload_all["ranks"][1]["rebuild_weights"]["views"]
                .as_array()
                .unwrap()
                .len(),
            12
        );
        assert_eq!(
            payload_all["ranks"][0]["rebuild_weights"]["views"][0]["name"],
            "model.layers.0.mlp.weight.repeated_name_for_compression"
        );
        assert_eq!(
            payload_all["ranks"][0]["rebuild_weights"]["views"][0]["offset"],
            0
        );
        assert_eq!(
            payload_all["ranks"][1]["rebuild_weights"]["views"][1]["name"],
            "model.layers.1.mlp.weight.repeated_name_for_compression"
        );
        assert_eq!(
            payload_all["ranks"][1]["rebuild_weights"]["views"][1]["offset"],
            16
        );
        assert_eq!(
            payload_all["ranks"][1]["rebuild_weights"]["unavailable"],
            json!(["scratch.1", "scratch.2"])
        );
        assert_eq!(payload_all["ranks"][2]["rebuild_weights"]["version"], 99);
        assert_eq!(
            payload_all["ranks"][2]["rebuild_weights"]["views"],
            json!([])
        );
        assert!(payload_all["ranks"][3]["rebuild_weights"].is_null());

        // Corrupted compressed prepared_weights fails loudly instead of silently reporting null.
        let mut corrupt = make_payload_rank(0, None);
        corrupt.compressed_prepared_weights = Some(pwire::CompressedPreparedWeightCatalog {
            zstd: vec![0xff, 0x00, 0xaa],
            decoded_nbytes: 64,
        });
        let corrupt_err = payload_rebuild_weights_json(&corrupt, InspectionOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            corrupt_err.contains("decode prepared weight catalog"),
            "unexpected corrupt catalog error: {corrupt_err}"
        );

        // Conflicting inline + compressed catalogs must also fail loudly.
        let mut conflicting = payload_ranks[0].clone();
        conflicting.compressed_prepared_weights =
            payload_ranks[1].compressed_prepared_weights.clone();
        let conflict_err = payload_rebuild_weights_json(&conflicting, InspectionOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            conflict_err.contains("both inline and compressed prepared weight catalogs"),
            "unexpected conflicting catalog error: {conflict_err}"
        );
    }

    #[test]
    fn payload_description_exposes_3d_strided_fields_and_external_repository_hints() {
        let payload_id = vec![0x42u8; 32];
        let locations = pwire::LocationSet {
            version: 1,
            locations: vec![pwire::PayloadLocation {
                payload_id: payload_id.clone(),
                file: "weights/shard-00/group-000.safetensors".into(),
                tensor: "flare.payload".into(),
                external_repository_id: 2,
            }],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![pwire::ExternalRepositoryHint {
                id: 2,
                repository: "org/weights--v2".into(),
                commit_sha: "0123456789abcdef0123456789abcdef01234567".into(),
            }],
        };
        let rank_body = pwire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            initializers: vec![pwire::Initializer {
                allocation: "w0".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 0,
                        nbytes: 128,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: payload_id.clone(),
                        offset: 128,
                        nbytes: 1024,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 256,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "w1".into(),
                    destination_offset: 32,
                    destination_stride: 512,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 8,
                    inner_source_stride: 32,
                    inner_destination_stride: 64,
                }],
            }],
            ..Default::default()
        };

        let init_json = initializer_detail(&rank_body, &locations);
        assert_eq!(init_json.len(), 1);
        assert_eq!(init_json[0]["external_repository_id"], 2);
        assert_eq!(init_json[0]["file"], "weights/shard-00/group-000.safetensors");

        let strided_json = strided_initializer_detail(&rank_body, &locations);
        assert_eq!(strided_json.len(), 1);
        assert_eq!(strided_json[0]["external_repository_id"], 2);
        assert_eq!(strided_json[0]["fields"][0]["inner_count"], 8);
        assert_eq!(strided_json[0]["fields"][0]["inner_source_stride"], 32);
        assert_eq!(strided_json[0]["fields"][0]["inner_destination_stride"], 64);

        let ext_repos = external_repositories_json(&locations);
        assert_eq!(ext_repos.len(), 1);
        assert_eq!(ext_repos[0]["id"], 2);
        assert_eq!(ext_repos[0]["repository"], "org/weights--v2");
        assert_eq!(
            ext_repos[0]["commit_sha"],
            "0123456789abcdef0123456789abcdef01234567"
        );
    }
}
