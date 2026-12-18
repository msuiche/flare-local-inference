/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Decode generated Protobuf messages into the validated runtime description.

use super::format::*;
use crate::Result;
use crate::core::schema::wire as payload;
use std::collections::HashMap;

pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/flare.runtime.rs"));
}

#[allow(deprecated)]
impl wire::RebuildManifest {
    /// Resolve the recorded draft-body conversion for preparation compatibility.
    /// An omitted DFlash2 override inherits online conversion's `all` scope;
    /// an omitted scope itself means `all` in persisted rebuild metadata.
    pub fn effective_draft_body_quantization(&self) -> Option<&str> {
        let speculation = self.speculation.as_ref()?;
        speculation.draft_body_quantization.as_deref().or_else(|| {
            (speculation.method == "dflash2"
                && self.online_mxfp8
                && matches!(self.online_mxfp8_scope.as_str(), "" | "all"))
            .then_some("mxfp8")
        })
    }
}

impl wire::ExecutionGraph {
    pub(super) fn packed_tokens(&self) -> u64 {
        if self.kind == "mixed" {
            self.prefill_capacity.saturating_add(
                self.batch_capacity
                    .saturating_sub(1)
                    .saturating_mul(self.token_capacity),
            )
        } else if self.packed_token_capacity != 0 {
            self.packed_token_capacity
        } else {
            self.batch_capacity.saturating_mul(self.token_capacity)
        }
    }
}

pub(super) fn size(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid("resource size exceeds host address space"))
}

pub(super) fn parse_core_parameter_declarations(
    contract: &wire::ModelContract,
) -> Result<Vec<crate::model::contract::CoreParameter>> {
    let mut parsed = Vec::with_capacity(contract.core_parameters.len());
    for parameter in &contract.core_parameters {
        let default_value = required(parameter.default_value, "core parameter default_value")?;
        let range = match &parameter.range {
            Some(range) => Some(crate::model::contract::CoreParameterRange {
                min: required(range.min, "core parameter range min")?,
                max: required(range.max, "core parameter range max")?,
            }),
            None => None,
        };
        parsed.push(crate::model::contract::CoreParameter {
            name: parameter.name.clone(),
            default_value,
            range,
        });
    }
    crate::model::contract::validate_core_parameter_declarations(&parsed)
        .map_err(|error| invalid(error.to_string()))?;
    Ok(parsed)
}

pub(super) fn validate_core_parameter_declarations(contract: &wire::ModelContract) -> Result<()> {
    parse_core_parameter_declarations(contract).map(|_| ())
}

pub(super) fn serving_contract(
    value: wire::ServingContract,
    _prepared_concurrency: u64,
) -> Result<serde_json::Value> {
    let Some(contract) = value.model_contract.as_ref() else {
        return Err(invalid("unsupported prepared model contract version; re-export the model core"));
    };
    if !(1..=3).contains(&contract.version) {
        return Err(invalid("unsupported prepared model contract version; re-export the model core"));
    }
    validate_core_parameter_declarations(contract)?;
    if let Some(bounds) = contract.iteration_bounds.as_ref() {
        let parsed = crate::model::contract::IterationBounds {
            default_steps: bounds.default_steps,
            min_steps: bounds.min_steps,
            max_steps: bounds.max_steps,
        };
        parsed
            .validate()
            .map_err(|error| invalid(error.to_string()))?;
    }
    for graph in &contract.graphs {
        for output in &graph.outputs {
            if output.buffer.is_empty() {
                return Err(invalid("graph output binding requires a nonempty buffer name"));
            }
            crate::model::contract::OutputKind::try_from(output.kind)
                .map_err(|error| invalid(error.to_string()))?;
        }
    }
    let mut value = serde_json::to_value(value).map_err(|e| invalid(e.to_string()))?;
    value.as_object_mut().unwrap().retain(|_, v| !v.is_null());
    Ok(value)
}

pub(super) fn sampling_defaults(
    value: wire::DefaultSamplingParameters,
) -> Result<serde_json::Value> {
    let sampling = crate::model::SamplingParameters {
        seed: required(value.seed, "sampling seed")?,
        temperature: required(value.temperature, "sampling temperature")?,
        top_k: required(value.top_k, "sampling top_k")?,
        top_p: required(value.top_p, "sampling top_p")?,
        min_p: required(value.min_p, "sampling min_p")?,
        repetition_penalty: required(value.repetition_penalty, "sampling repetition_penalty")?,
        presence_penalty: required(value.presence_penalty, "sampling presence_penalty")?,
        frequency_penalty: required(value.frequency_penalty, "sampling frequency_penalty")?,
    };
    sampling
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    let mut result = serde_json::json!({
        "seed": sampling.seed, "temperature": sampling.temperature, "top_k": sampling.top_k,
        "top_p": sampling.top_p, "min_p": sampling.min_p,
        "repetition_penalty": sampling.repetition_penalty, "presence_penalty": sampling.presence_penalty,
        "frequency_penalty": sampling.frequency_penalty,
    });
    if let Some(ranges) = value.ranges {
        let ranges = sampling_ranges(ranges)?;
        ranges
            .validate(&sampling)
            .map_err(|error| invalid(error.to_string()))?;
        result["ranges"] =
            serde_json::to_value(ranges).map_err(|error| invalid(error.to_string()))?;
    }
    Ok(result)
}

fn sampling_ranges(value: wire::SamplingRanges) -> Result<crate::model::SamplingRanges> {
    use crate::model::{SamplingRange, SamplingRanges};
    let float = |range: wire::SamplingFloatRange| -> Result<SamplingRange<f32>> {
        Ok(SamplingRange {
            min: required(range.min, "sampling range min")?,
            max: required(range.max, "sampling range max")?,
        })
    };
    Ok(SamplingRanges {
        temperature: value.temperature.map(float).transpose()?,
        top_p: value.top_p.map(float).transpose()?,
        min_p: value.min_p.map(float).transpose()?,
        repetition_penalty: value.repetition_penalty.map(float).transpose()?,
        presence_penalty: value.presence_penalty.map(float).transpose()?,
        frequency_penalty: value.frequency_penalty.map(float).transpose()?,
        top_k: value
            .top_k
            .map(|range| -> Result<SamplingRange<i32>> {
                Ok(SamplingRange {
                    min: required(range.min, "sampling range min")?,
                    max: required(range.max, "sampling range max")?,
                })
            })
            .transpose()?,
    })
}

#[cfg(test)]
pub(super) fn frontend_settings(value: wire::FrontendSettings) -> Result<serde_json::Value> {
    frontend_settings_for(value, false)
}

pub(super) fn frontend_settings_for(
    value: wire::FrontendSettings,
    diffusion: bool,
) -> Result<serde_json::Value> {
    let encoder = wire::PromptEncoder::try_from(value.prompt_encoder)
        .map_err(|_| invalid("unsupported prompt encoder"))?;
    if !diffusion && encoder == wire::PromptEncoder::PromptRawText {
        return Err(invalid(
            "raw text prompt encoding is only supported for diffusion models",
        ));
    }
    let tokens = required(value.tokenizer, "tokenizer settings")?;
    if (!diffusion && value.eos_token_ids.is_empty())
        || value.eos_token_ids.len() > 8
        || value
            .eos_token_ids
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != value.eos_token_ids.len()
    {
        return Err(invalid(if diffusion {
            "EOS token IDs must be at most eight distinct values"
        } else {
            "EOS token IDs must be one through eight distinct values"
        }));
    }
    let tokenizer = serde_json::json!({
        "bos_token": tokens.bos_token, "eos_token": tokens.eos_token, "unk_token": tokens.unk_token,
        "sep_token": tokens.sep_token, "pad_token": tokens.pad_token, "cls_token": tokens.cls_token,
        "mask_token": tokens.mask_token,
        "additional_special_tokens": tokens.additional_special_tokens.map(|tokens| serde_json::json!({"values": tokens.values})),
    });
    let image = value
        .image
        .map(|image| -> Result<serde_json::Value> {
            use wire::image_settings::Profile;
            Ok(match required(image.profile, "image profile")? {
                Profile::Qwen(config) => serde_json::json!({"qwen": {
                    "min_pixels": config.min_pixels, "max_pixels": config.max_pixels,
                    "position_side": config.position_side, "image_token_id": config.image_token_id,
                    "video_token_id": config.video_token_id,
                }}),
                Profile::Mimo(config) => serde_json::json!({"mimo": {
                    "min_pixels": config.min_pixels, "max_pixels": config.max_pixels,
                    "image_mean": config.image_mean, "image_std": config.image_std,
                }}),
                Profile::PatchMerge(config) => serde_json::json!({"patch_merge": {
                    "patch_size": config.patch_size, "min_pixels": config.min_pixels, "max_pixels": config.max_pixels,
                    "image_mean": config.image_mean, "image_std": config.image_std,
                    "image_token": config.image_token, "start_token": config.start_token, "end_token": config.end_token,
                }}),
                Profile::AreaBudget(config) => serde_json::json!({"area_budget": {
                    "patch_size": config.patch_size, "pooling_kernel_size": config.pooling_kernel_size,
                    "max_soft_tokens": config.max_soft_tokens,
                }}),
                Profile::MaxSidePatchMerge(config) => serde_json::json!({"max_side_patch_merge": {
                    "patch_size": config.patch_size,
                    "spatial_merge_size": config.spatial_merge_size,
                    "max_image_size": config.max_image_size,
                    "image_mean": config.image_mean,
                    "image_std": config.image_std,
                    "image_token": config.image_token,
                    "image_break_token": config.image_break_token,
                    "image_end_token": config.image_end_token,
                }}),
                Profile::DeepseekRowMajor(config) => serde_json::json!({"deepseek_row_major": {
                    "min_pixels": config.min_pixels, "max_tokens": config.max_tokens,
                    "max_width_height_ratio": config.max_width_height_ratio,
                }}),
                Profile::Deepseek4(_) => serde_json::json!({"deepseek4": {}}),
                Profile::Moonvit(_) => serde_json::json!({"moonvit": {}}),
                Profile::Step(_) => serde_json::json!({"step": {}}),
                Profile::Radio(_) => serde_json::json!({"radio": {}}),
                Profile::Glm(_) => serde_json::json!({"glm": {}}),
                Profile::PaddedGrid(_) => serde_json::json!({"padded_grid": {}}),
            })
        })
        .transpose()?;
    Ok(
        serde_json::json!({"tokenizer": tokenizer, "image": image, "eos_token_ids": value.eos_token_ids,
                          "template_encoding": value.template_encoding,
                          "prompt_encoder": value.prompt_encoder,
                          "image_placeholder_token_id": value.image_placeholder_token_id}),
    )
}
fn required<T>(value: Option<T>, name: &str) -> Result<T> {
    value.ok_or_else(|| invalid(format!("missing protobuf {name}")))
}
fn convert<T, U>(values: Vec<T>, f: impl Fn(T) -> Result<U>) -> Result<Vec<U>> {
    values.into_iter().map(f).collect()
}
fn array<T, const N: usize>(values: Vec<T>, name: &str) -> Result<[T; N]> {
    values
        .try_into()
        .map_err(|_| invalid(format!("invalid protobuf {name} width")))
}
fn reference(value: wire::Reference) -> Result<Reference> {
    Ok(Reference {
        allocation: value.allocation,
        offset: size(value.offset)?,
    })
}
fn relocation(value: wire::Relocation) -> Result<Relocation> {
    Ok(Relocation {
        offset: size(value.offset)?,
        target: reference(required(value.target, "relocation target")?)?,
        kind: match wire::RelocationKind::try_from(value.kind) {
            Ok(wire::RelocationKind::Pointer) => RelocationKind::Pointer,
            Ok(wire::RelocationKind::TensorMap) => RelocationKind::TensorMap,
            Err(_) => return Err(invalid("unknown protobuf relocation kind")),
        },
    })
}
fn blob(value: wire::Blob) -> Result<Blob> {
    Ok(Blob {
        data: value.data,
        relocations: convert(value.relocations, relocation)?,
    })
}
pub(super) fn node(value: wire::Node) -> Result<Node> {
    use wire::node::Operation;
    Ok(match required(value.operation, "node operation")? {
        Operation::Kernel(value) => {
            let cooperative_grid_policy = match wire::CooperativeGridPolicy::try_from(
                value.cooperative_grid_policy,
            ) {
                Ok(wire::CooperativeGridPolicy::Unspecified) => CooperativeGridPolicy::Unspecified,
                Ok(wire::CooperativeGridPolicy::ClampLargestAxis) => {
                    CooperativeGridPolicy::ClampLargestAxis
                }
                Ok(wire::CooperativeGridPolicy::Fixed) => CooperativeGridPolicy::Fixed,
                Err(_) => return Err(invalid("unsupported cooperative grid policy")),
            };
            Node::Kernel {
                function: size(value.function)?,
                grid: array(value.grid, "kernel grid")?,
                block: array(value.block, "kernel block")?,
                shared: value.shared,
                arguments: convert(value.arguments, blob)?,
                attributes: convert(value.attributes, |value| {
                    Ok(Attribute {
                        id: value.id,
                        value: blob(required(value.value, "node attribute")?)?,
                    })
                })?,
                cooperative_grid_policy,
            }
        }
        Operation::Memset(value) => Node::Memset {
            destination: reference(required(value.destination, "memset destination")?)?,
            pitch: size(value.pitch)?,
            value: value.value,
            element_size: value.element_size,
            width: size(value.width)?,
            height: size(value.height)?,
        },
        Operation::Copy(value) => Node::Copy {
            source: reference(required(value.source, "copy source")?)?,
            destination: reference(required(value.destination, "copy destination")?)?,
            nbytes: size(value.nbytes)?,
        },
        Operation::Empty(_) => Node::Empty,
        Operation::EventWait(value) => Node::EventWait { event: value.event },
        Operation::BatchMemOp(value) => Node::BatchMemOp {
            ops: convert(value.ops, |entry| {
                let address = entry.address.map(reference).transpose()?;
                super::format::validate_batch_mem_op_entry(
                    entry.operation,
                    address,
                    entry.value,
                    entry.flags,
                )
            })?,
            flags: value.flags,
        },
    })
}

fn normalize_execution(execution: &mut Option<wire::Execution>) -> Result<()> {
    if let Some(execution) = execution {
        for graph in &mut execution.graphs {
            if graph.kind == "speculative" && graph.packed_token_capacity == 0 {
                graph.packed_token_capacity = graph
                    .batch_capacity
                    .checked_mul(graph.token_capacity)
                    .ok_or_else(|| invalid("rectangular speculative capacity overflow"))?;
            }
        }
    }
    Ok(())
}

pub(super) fn validate_grammar_delivery(core: &Core, execution: &wire::Execution) -> Result<()> {
    let Some(gd) = execution.grammar_delivery.as_ref() else {
        if execution.graphs.iter().any(|graph| graph.grammar_delivery) {
            return Err(invalid(
                "graph declares grammar_delivery without Execution.grammar_delivery",
            ));
        }
        return Ok(());
    };
    let req_cap = size(execution.max_active)?
        .checked_next_power_of_two()
        .ok_or_else(|| invalid("execution max_active overflow"))?;
    let completion_cap =
        crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity);
    let desc = crate::grammar_delivery::Descriptor {
        mailbox_buffer: gd.mailbox_buffer.clone(),
        row_mask_index_buffer: gd.row_mask_index_buffer.clone(),
        masks_buffer: gd.masks_buffer.clone(),
        ready_event: gd.ready_event.clone(),
        max_packed_rows: gd.max_packed_rows as usize,
        mask_words: gd.mask_words as usize,
        commit_token_capacity: gd.commit_token_capacity as usize,
        readiness_interval: gd.readiness_interval.map(|v| v as usize),
    };
    desc.validate(req_cap, completion_cap)
        .map_err(|error| invalid(error.to_string()))?;
    if !core.events.contains(&gd.ready_event) {
        return Err(invalid(
            "grammar delivery ready_event must be declared in core events",
        ));
    }
    let mailbox_buf = execution
        .buffers
        .iter()
        .find(|b| b.name == gd.mailbox_buffer)
        .ok_or_else(|| invalid("grammar delivery mailbox_buffer is not registered"))?;
    let mailbox_ref = mailbox_buf
        .reference
        .as_ref()
        .ok_or_else(|| invalid("grammar delivery mailbox_buffer lacks allocation reference"))?;
    let mailbox_alloc = core
        .allocations
        .iter()
        .find(|a| a.name == mailbox_ref.allocation && matches!(a.memory, Memory::MappedHost))
        .ok_or_else(|| {
            invalid("grammar delivery mailbox_buffer must reside in a mapped host allocation")
        })?;
    let mailbox_required =
        crate::grammar_delivery::mailbox_bytes(req_cap, desc.commit_token_capacity)
            .ok_or_else(|| invalid("grammar delivery mailbox size overflow"))?;
    if mailbox_buf.dtype != "int64"
        || size(mailbox_buf.nbytes)? < mailbox_required
        || size(mailbox_ref.offset)?
            .checked_add(size(mailbox_buf.nbytes)?)
            .is_none_or(|end| end > mailbox_alloc.nbytes)
    {
        return Err(invalid(
            "grammar delivery mailbox_buffer must be int64 in mapped host storage covering request capacity",
        ));
    }
    let rmi_buf = execution
        .buffers
        .iter()
        .find(|b| b.name == gd.row_mask_index_buffer)
        .ok_or_else(|| invalid("grammar delivery row_mask_index_buffer is not registered"))?;
    if rmi_buf.dtype != "int32" || rmi_buf.shape != [gd.max_packed_rows as u64] {
        return Err(invalid(
            "grammar delivery row_mask_index_buffer must be int32[max_packed_rows]",
        ));
    }
    let masks_buf = execution
        .buffers
        .iter()
        .find(|b| b.name == gd.masks_buffer)
        .ok_or_else(|| invalid("grammar delivery masks_buffer is not registered"))?;
    if masks_buf.dtype != "int32"
        || masks_buf.shape != [gd.max_packed_rows as u64, gd.mask_words as u64]
    {
        return Err(invalid(
            "grammar delivery masks_buffer must be int32[max_packed_rows, mask_words]",
        ));
    }
    Ok(())
}

pub(super) fn validate_persistent_workers(core: &Core, execution: &wire::Execution) -> Result<()> {
    if execution.persistent_workers.len() > 1 {
        return Err(invalid(
            "at most one persistent worker is supported per rank",
        ));
    }
    let Some(worker) = execution.persistent_workers.first() else {
        return Ok(());
    };
    if worker.worker_sm_count == 0 {
        return Err(invalid(
            "persistent worker requires a positive worker_sm_count",
        ));
    }
    if worker.graph.is_empty() || !core.graphs.iter().any(|g| g.name == worker.graph) {
        return Err(invalid(
            "persistent worker references an unknown graph",
        ));
    }
    if execution.graphs.iter().any(|g| g.name == worker.graph)
        || execution
            .tuning_graphs
            .iter()
            .any(|g| g.name == worker.graph)
    {
        return Err(invalid(
            "persistent worker graph must be distinct from serving and tuning graphs",
        ));
    }
    let stop_flag = worker
        .stop_flag
        .as_ref()
        .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
    let stop_alloc = core
        .allocations
        .iter()
        .find(|a| {
            a.name == stop_flag.allocation
                && matches!(a.memory, Memory::MappedHost)
                && a.sizing.is_none()
        })
        .ok_or_else(|| {
            invalid("persistent worker stop flag must reside in a mapped host allocation")
        })?;
    let stop_offset = size(stop_flag.offset)?;
    let stop_end = stop_offset
        .checked_add(4)
        .ok_or_else(|| invalid("persistent worker stop flag offset overflow"))?;
    if stop_offset % 4 != 0 || stop_end > stop_alloc.nbytes {
        return Err(invalid(
            "persistent worker stop flag offset must be 4-byte aligned and in bounds",
        ));
    }
    match (worker.metrics.as_ref(), worker.metrics_count) {
        (None, 0) => {}
        (Some(_), 0) => {
            return Err(invalid(
                "persistent worker metrics reference requires a positive metrics_count",
            ));
        }
        (None, _) => {
            return Err(invalid(
                "persistent worker metrics_count requires a metrics reference",
            ));
        }
        (Some(metrics), count) => {
            let metrics_alloc = core
                .allocations
                .iter()
                .find(|a| {
                    a.name == metrics.allocation
                        && matches!(a.memory, Memory::MappedHost)
                        && a.sizing.is_none()
                })
                .ok_or_else(|| {
                    invalid("persistent worker metrics must reside in a mapped host allocation")
                })?;
            let metrics_offset = size(metrics.offset)?;
            let metrics_bytes = (count as usize)
                .checked_mul(std::mem::size_of::<u64>())
                .ok_or_else(|| invalid("persistent worker metrics size overflow"))?;
            let metrics_end = metrics_offset
                .checked_add(metrics_bytes)
                .ok_or_else(|| invalid("persistent worker metrics offset overflow"))?;
            if metrics_offset % std::mem::align_of::<u64>() != 0
                || metrics_end > metrics_alloc.nbytes
            {
                return Err(invalid(
                    "persistent worker metrics offset must be 8-byte aligned and in bounds",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_async_transfers(core: &Core, execution: &wire::Execution) -> Result<()> {
    let mut names = std::collections::HashSet::with_capacity(execution.async_transfers.len());
    for channel in &execution.async_transfers {
        if channel.name.is_empty() || !names.insert(channel.name.as_str()) {
            return Err(invalid(
                "async transfer channel names must be nonempty and unique",
            ));
        }
        if !crate::async_transfer::validate_control_layout(
            channel.control_bytes,
            channel.ring_capacity,
            channel.completion_slots,
            channel.alignment,
        ) {
            return Err(invalid(format!(
                "async transfer channel {:?} has invalid ring, completion, or alignment layout",
                channel.name
            )));
        }
        let device_pool = core
            .allocations
            .iter()
            .find(|a| a.name == channel.device_pool && matches!(a.memory, Memory::Device))
            .ok_or_else(|| {
                invalid(format!(
                    "async transfer channel {:?} references unknown or non-device pool {:?}",
                    channel.name, channel.device_pool
                ))
            })?;
        if device_pool
            .sizing
            .as_ref()
            .is_some_and(|s| s.capacity != wire::Capacity::DevicePool as i32)
        {
            return Err(invalid(format!(
                "async transfer channel {:?} device pool cannot use KV or state-row sizing",
                channel.name
            )));
        }
        let control = channel.control.as_ref().ok_or_else(|| {
            invalid(format!(
                "async transfer channel {:?} requires a mapped-host control reference",
                channel.name
            ))
        })?;
        let control_alloc = core
            .allocations
            .iter()
            .find(|a| {
                a.name == control.allocation
                    && matches!(a.memory, Memory::MappedHost)
                    && a.sizing.is_none()
            })
            .ok_or_else(|| {
                invalid(format!(
                    "async transfer channel {:?} control must reside in a mapped host allocation",
                    channel.name
                ))
            })?;
        let control_offset = size(control.offset)?;
        let control_bytes = size(channel.control_bytes)?;
        if control_offset % 64 != 0
            || control_offset
                .checked_add(control_bytes)
                .is_none_or(|end| end > control_alloc.nbytes)
        {
            return Err(invalid(format!(
                "async transfer channel {:?} control range must be 64-byte aligned and in bounds",
                channel.name
            )));
        }
        if let Some(dev_comp) = channel.device_completions.as_ref() {
            let comp_alloc = core
                .allocations
                .iter()
                .find(|a| {
                    a.name == dev_comp.allocation
                        && matches!(a.memory, Memory::Device)
                        && a.sizing.is_none()
                })
                .ok_or_else(|| {
                    invalid(format!(
                        "async transfer channel {:?} device completions must reside in a fixed device allocation",
                        channel.name
                    ))
                })?;
            let comp_offset = size(dev_comp.offset)?;
            let comp_bytes = (channel.completion_slots as usize)
                .checked_mul(std::mem::size_of::<u64>())
                .ok_or_else(|| invalid("async transfer completion table size overflow"))?;
            if comp_offset % 8 != 0
                || comp_offset
                    .checked_add(comp_bytes)
                    .is_none_or(|end| end > comp_alloc.nbytes)
            {
                return Err(invalid(format!(
                    "async transfer channel {:?} device completions must be 8-byte aligned and in bounds",
                    channel.name
                )));
            }
        }
        if !channel.extents.is_empty()
            && core
                .external_extents
                .iter()
                .any(|t| t.channel == channel.name)
        {
            return Err(invalid(format!(
                "async transfer channel {:?} cannot declare both inline extents and an external extent table",
                channel.name
            )));
        }
    }
    for table in &core.external_extents {
        if !names.contains(table.channel.as_str()) {
            return Err(invalid(format!(
                "external extent table references unknown async transfer channel {:?}",
                table.channel
            )));
        }
    }
    Ok(())
}

pub(super) fn decode(mut value: wire::BundleIndex) -> Result<Core> {
    normalize_execution(&mut value.execution)?;
    let context = required(value.context, "CUDA context")?;
    let core = Core {
        resources: value.resources,
        events: value.events,
        architecture: array(value.architecture, "architecture")?,
        context: Context {
            flags: context.flags,
            cache: context.cache,
            limits: convert(context.limits, |v| Ok([size(v.id)?, size(v.value)?]))?,
        },
        reservations: convert(value.reservations, |v| {
            Ok(Reservation {
                address: v.address,
                nbytes: size(v.nbytes)?,
            })
        })?,
        allocations: convert(value.allocations, |v| {
            Ok(Allocation {
                name: v.name,
                sizing: v.sizing,
                nbytes: size(v.nbytes)?,
                alignment: size(v.alignment)?,
                file: v.file,
                data_spans: convert(v.data_spans, |v| Ok([size(v.offset)?, size(v.nbytes)?]))?,
                sources: vec![],
                relocations: convert(v.relocations, relocation)?,
                address: v.address,
                memory: match wire::Memory::try_from(v.memory) {
                    Ok(wire::Memory::Device) => Memory::Device,
                    Ok(wire::Memory::MappedHost) => Memory::MappedHost,
                    Ok(wire::Memory::Peer) => Memory::Peer,
                    Err(_) => return Err(invalid("unknown protobuf memory kind")),
                },
            })
        })?,
        modules: convert(value.modules, |v| {
            Ok(Module {
                name: v.name,
                file: v.file,
                globals: convert(v.globals, |v| {
                    Ok(Global {
                        symbol: v.symbol,
                        file: v.file,
                        nbytes: size(v.nbytes)?,
                        relocations: convert(v.relocations, relocation)?,
                    })
                })?,
            })
        })?,
        functions: convert(
            value.functions.into_iter().enumerate().collect(),
            |(id, v)| {
                Ok(Function {
                    id,
                    module: v.module,
                    symbol: v.symbol,
                    parameter_sizes: convert(v.parameter_sizes, size)?,
                    attributes: v.attributes.into_iter().map(|v| [v.id, v.value]).collect(),
                })
            },
        )?,
        graphs: convert(value.graphs, |v| {
            Ok(Graph {
                name: v.name,
                flags: v.flags,
                resource: v.resource,
                node_count: size(v.node_count)?,
                edge_count: size(v.edge_count)?,
                functions: convert(v.functions, size)?,
                min_compute_sms: v.min_compute_sms,
                max_cluster_size: v.max_cluster_size,
            })
        })?,
        execution: value.execution,
        external_extents: vec![],
        strided_initializers: vec![],
    };
    Ok(core)
}

pub(super) fn edge(value: wire::Edge) -> Result<Edge> {
    Ok(Edge {
        source: size(value.source)?,
        destination: size(value.destination)?,
        data: array(value.data, "edge data")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    #[allow(deprecated)]
    fn draft_body_precision_resolves_only_documented_inheritance() {
        for (method, online, scope, explicit, expected) in [
            ("dflash2", true, "all", None, Some("mxfp8")),
            ("dflash2", true, "", None, Some("mxfp8")),
            ("dflash2", false, "all", None, None),
            ("dflash2", false, "", None, None),
            ("dflash2", true, "kda-input", None, None),
            ("dflash2", true, "unknown", None, None),
            ("mtp", true, "all", None, None),
            ("", true, "all", None, None),
            ("dflash2", true, "all", Some("mxfp8"), Some("mxfp8")),
            ("dflash2", true, "kda-input", Some("mxfp8"), Some("mxfp8")),
            ("dflash2", false, "all", Some("mxfp8"), Some("mxfp8")),
            ("dflash2", true, "all", Some("unknown"), Some("unknown")),
            ("dflash2", true, "all", Some(""), Some("")),
        ] {
            let manifest = wire::RebuildManifest {
                online_mxfp8: online,
                online_mxfp8_scope: scope.into(),
                speculation: Some(wire::RebuildSpeculation {
                    method: method.into(),
                    draft_body_quantization: explicit.map(str::to_owned),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let encoded = manifest.encode_to_vec();
            let decoded = wire::RebuildManifest::decode(encoded.as_slice()).unwrap();
            assert_eq!(decoded.effective_draft_body_quantization(), expected);
            assert_eq!(decoded.encode_to_vec(), encoded);
        }
        let no_draft = wire::RebuildManifest {
            online_mxfp8: true,
            online_mxfp8_scope: "all".into(),
            ..Default::default()
        };
        assert_eq!(no_draft.effective_draft_body_quantization(), None);
    }

    #[test]
    fn history_region_replicated_reaches_prepared_contract_and_defaults_false() {
        let region = |replicated| wire::HistoryRegion {
            kind: wire::HistoryKind::PagedLatent as i32,
            storage: Some(wire::StateView {
                buffer: "latent".into(), offset: 0, stride: 64, nbytes: 64,
            }),
            tokens_per_record: 1,
            window_tokens: 0,
            replicated,
        };
        for replicated in [false, true] {
            let contract = wire::ServingContract {
                model_contract: Some(wire::ModelContract {
                    version: 3,
                    cache: Some(wire::CacheContract {
                        page_tokens: 16,
                        regions: vec![region(replicated)],
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let decoded =
                wire::ServingContract::decode(contract.encode_to_vec().as_slice()).unwrap();
            let config = serving_contract(decoded, 8).unwrap();
            let prepared: crate::model::contract::HistoryRegion =
                serde_json::from_value(config["model_contract"]["cache"]["regions"][0].clone())
                    .unwrap();
            assert_eq!(prepared.replicated, replicated);
        }

        // Cores written before the field existed carry no `replicated` key.
        let mut legacy = serde_json::to_value(region(true)).unwrap();
        legacy.as_object_mut().unwrap().remove("replicated");
        let wire_region: wire::HistoryRegion = serde_json::from_value(legacy.clone()).unwrap();
        assert!(!wire_region.replicated);
        let prepared: crate::model::contract::HistoryRegion =
            serde_json::from_value(legacy).unwrap();
        assert!(!prepared.replicated);
    }

    #[test]
    fn supported_contract_versions_preserve_their_declared_version() {
        for version in [1, 2, 3] {
            let contract = wire::ServingContract {
                model_contract: Some(wire::ModelContract { version, ..Default::default() }),
                ..Default::default()
            };
            let config = serving_contract(contract, 8).unwrap();
            assert_eq!(config["model_contract"]["version"], version);
        }
    }

    #[test]
    fn omitted_speculative_target_capacity_preserves_rectangular_geometry() {
        let bundle = |batch, width, packed| wire::BundleIndex {
            architecture: vec![12, 1],
            context: Some(wire::Context::default()),
            execution: Some(wire::Execution {
                abi_version: 3,
                graphs: vec![wire::ExecutionGraph {
                    kind: "speculative".into(), batch_capacity: batch,
                    token_capacity: width, packed_token_capacity: packed,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        for (batch, width, packed, expected) in [(2, 4, 0, 8), (8, 1, 0, 8), (2, 4, 6, 6)] {
            let core = decode(bundle(batch, width, packed)).unwrap();
            assert_eq!(core.execution.unwrap().graphs[0].packed_token_capacity, expected);
        }
        assert!(decode(bundle(u64::MAX, 2, 0)).is_err());
    }

    #[test]
    fn rebuild_catalogs_do_not_change_native_bundle_loading() {
        // SM120 architecture and an empty CUDA context, serialized without a catalog.
        let bytes = [10, 2, 12, 0, 66, 0];
        let legacy = wire::BundleIndex::decode(bytes.as_slice()).unwrap();
        assert!(legacy.rebuild_weights.is_none());
        let expected = decode(legacy.clone()).unwrap();
        for version in [0, 1, 99] {
            let mut described = legacy.clone();
            described.rebuild_weights = Some(wire::RebuildWeights {
                version,
                unavailable: vec!["weights".into()],
                ..Default::default()
            });
            let actual = decode(described).unwrap();
            assert_eq!(actual.architecture, expected.architecture);
            assert_eq!(actual.context.flags, expected.context.flags);
            assert_eq!(actual.allocations.len(), expected.allocations.len());
            assert_eq!(actual.graphs.len(), expected.graphs.len());
        }
    }

    fn defaults() -> wire::DefaultSamplingParameters {
        wire::DefaultSamplingParameters {
            seed: Some(u64::MAX),
            temperature: Some(1.),
            top_k: Some(-1),
            top_p: Some(0.95),
            min_p: Some(0.),
            repetition_penalty: Some(1.),
            presence_penalty: Some(0.),
            frequency_penalty: Some(0.),
            ranges: None,
        }
    }

    #[test]
    fn sampling_round_trip_preserves_explicit_zeroes_and_uint64_seed() {
        let value = defaults();
        let decoded =
            wire::DefaultSamplingParameters::decode(value.encode_to_vec().as_slice()).unwrap();
        let json = sampling_defaults(decoded).unwrap();
        assert_eq!(json["seed"].as_u64(), Some(u64::MAX));
        assert_eq!(json["top_k"], -1);
        assert_eq!(json["frequency_penalty"], 0.);
        #[cfg(feature = "server")]
        {
            let sampling: crate::model::SamplingParameters = serde_json::from_value(json).unwrap();
            assert_eq!(sampling.seed, u64::MAX);
            assert_eq!(sampling.top_k, -1);
        }
    }

    #[test]
    fn serialized_sampling_without_ranges_preserves_defaults() {
        // DefaultSamplingParameters fields 1 through 8, without field 9.
        let bytes = [
            0x08, 0x00, 0x15, 0x00, 0x00, 0x80, 0x3f, 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0x01, 0x25, 0x33, 0x33, 0x73, 0x3f, 0x2d, 0x00, 0x00, 0x00, 0x00,
            0x35, 0x00, 0x00, 0x80, 0x3f, 0x3d, 0x00, 0x00, 0x00, 0x00, 0x45, 0x00, 0x00, 0x00,
            0x00,
        ];
        let decoded = wire::DefaultSamplingParameters::decode(bytes.as_slice()).unwrap();
        assert!(decoded.ranges.is_none());
        assert_eq!(
            decoded,
            wire::DefaultSamplingParameters {
                seed: Some(0),
                ..defaults()
            }
        );
        let json = sampling_defaults(decoded).unwrap();
        assert!(json.get("ranges").is_none());
        assert_eq!(json["seed"], 0);
        assert_eq!(json["top_k"], -1);
        assert_eq!(json["temperature"], 1.);
    }

    #[test]
    fn sampling_ranges_preserve_explicit_zero_bounds_and_reject_invalid_metadata() {
        let mut value = defaults();
        value.ranges = Some(wire::SamplingRanges {
            temperature: Some(wire::SamplingFloatRange {
                min: Some(0.5),
                max: Some(1.5),
            }),
            top_k: Some(wire::SamplingIntRange {
                min: Some(-1),
                max: Some(100),
            }),
            presence_penalty: Some(wire::SamplingFloatRange {
                min: Some(0.),
                max: Some(0.),
            }),
            ..Default::default()
        });
        let decoded =
            wire::DefaultSamplingParameters::decode(value.encode_to_vec().as_slice()).unwrap();
        let json = sampling_defaults(decoded).unwrap();
        assert_eq!(
            json["ranges"]["presence_penalty"],
            serde_json::json!({"min":0.,"max":0.})
        );
        assert_eq!(
            json["ranges"]["top_k"],
            serde_json::json!({"min":-1,"max":100})
        );
        for (min, max) in [
            (None, Some(1.5)),
            (Some(0.5), None),
            (Some(0.), Some(1.5)),
            (Some(1.5), Some(2.)),
            (Some(2.), Some(0.5)),
            (Some(f32::NAN), Some(1.5)),
            (Some(0.5), Some(f32::INFINITY)),
        ] {
            value.ranges.as_mut().unwrap().temperature =
                Some(wire::SamplingFloatRange { min, max });
            assert!(
                sampling_defaults(value.clone()).is_err(),
                "{min:?}..={max:?}"
            );
        }
        value.ranges = Some(wire::SamplingRanges {
            top_k: Some(wire::SamplingIntRange {
                min: None,
                max: Some(100),
            }),
            ..Default::default()
        });
        assert!(sampling_defaults(value).is_err());
    }

    #[test]
    fn incomplete_or_invalid_defaults_never_inherit_model_policy() {
        let mut value = defaults();
        value.top_k = None;
        assert!(
            sampling_defaults(value)
                .unwrap_err()
                .to_string()
                .contains("sampling top_k")
        );
        let mut value = defaults();
        value.top_p = Some(0.);
        assert!(sampling_defaults(value).is_err());
        let mut value = defaults();
        value.temperature = Some(f32::NAN);
        assert!(sampling_defaults(value).is_err());
    }

    #[test]
    fn frontend_round_trip_keeps_eos_and_empty_special_token_list_distinct_from_absence() {
        let value = wire::FrontendSettings {
            template_encoding: 0,
            prompt_encoder: 0,
            image_placeholder_token_id: None,
            tokenizer: Some(wire::TokenizerSettings {
                bos_token: Some("<bos>".into()),
                eos_token: Some("<eos>".into()),
                additional_special_tokens: Some(wire::TokenList { values: Vec::new() }),
                ..Default::default()
            }),
            eos_token_ids: vec![17, 23],
            image: None,
        };
        let decoded = wire::FrontendSettings::decode(value.encode_to_vec().as_slice()).unwrap();
        let json = frontend_settings(decoded).unwrap();
        assert_eq!(json["eos_token_ids"], serde_json::json!([17, 23]));
        assert_eq!(json["tokenizer"]["bos_token"], "<bos>");
        assert_eq!(
            json["tokenizer"]["additional_special_tokens"]["values"],
            serde_json::json!([])
        );
        assert!(json["tokenizer"]["pad_token"].is_null());
        #[cfg(feature = "server")]
        {
            let frontend: crate::frontend::FrontendSettings = serde_json::from_value(json).unwrap();
            assert!(
                frontend
                    .tokenizer
                    .additional_special_tokens
                    .unwrap()
                    .values
                    .is_empty()
            );
        }
    }

    #[test]
    fn serialized_text_and_deepseek_image_profiles_keep_their_meaning() {
        // Tokenizer field 1, optional image field 2, and packed EOS field 3
        // use the wire representation exported before row-major image profiles.
        for (bytes, image) in [
            (&[0x0a, 0x00, 0x1a, 0x01, 0x01][..], false),
            (
                &[0x0a, 0x00, 0x12, 0x02, 0x1a, 0x00, 0x1a, 0x01, 0x01][..],
                true,
            ),
        ] {
            let decoded = wire::FrontendSettings::decode(bytes).unwrap();
            let json = frontend_settings(decoded).unwrap();
            assert_eq!(json["eos_token_ids"], serde_json::json!([1]));
            assert_eq!(json["prompt_encoder"], 0);
            assert!(json["image_placeholder_token_id"].is_null());
            if image {
                assert_eq!(json["image"], serde_json::json!({"deepseek4": {}}));
            } else {
                assert!(json["image"].is_null());
            }
            #[cfg(feature = "server")]
            {
                let frontend: crate::frontend::FrontendSettings =
                    serde_json::from_value(json).unwrap();
                assert_eq!(
                    frontend.prompt_encoder,
                    crate::frontend::PromptEncoder::Jinja
                );
                assert_eq!(frontend.image_placeholder_token_id, None);
                if let Some(settings) = frontend.image {
                    let processor =
                        crate::frontend::images::ImageProcessor::load(settings, Default::default())
                            .unwrap();
                    assert!(processor.geometry(701, 503).unwrap().tokens <= 384);
                }
            }
        }
    }

    #[test]
    fn serialized_glm_profile_selects_only_image_preparation() {
        // Field 8 adds the GLM profile without changing any preceding profile tag.
        let bytes = &[0x0a, 0x00, 0x12, 0x02, 0x42, 0x00, 0x1a, 0x01, 0x01][..];
        let decoded = wire::FrontendSettings::decode(bytes).unwrap();
        let json = frontend_settings(decoded).unwrap();
        assert_eq!(json["image"], serde_json::json!({"glm": {}}));
        assert_eq!(json["prompt_encoder"], 0);
        #[cfg(feature = "server")]
        {
            let frontend: crate::frontend::FrontendSettings = serde_json::from_value(json).unwrap();
            let settings = frontend.image.unwrap();
            assert_eq!(
                settings.preparation_kind(),
                crate::model::contract::ImagePreparationKind::Glm
            );
            let processor =
                crate::frontend::images::ImageProcessor::load(settings, Default::default())
                    .unwrap();
            assert_eq!(processor.geometry(112, 112).unwrap().tokens, 16);
        }
    }

    #[test]
    fn serialized_padded_grid_profile_selects_only_image_preparation() {
        // Field 10 adds the padded-grid profile without changing any preceding profile tag.
        let bytes = &[0x0a, 0x00, 0x12, 0x02, 0x52, 0x00, 0x1a, 0x01, 0x01][..];
        let decoded = wire::FrontendSettings::decode(bytes).unwrap();
        let json = frontend_settings(decoded).unwrap();
        assert_eq!(json["image"], serde_json::json!({"padded_grid": {}}));
        #[cfg(feature = "server")]
        {
            let frontend: crate::frontend::FrontendSettings = serde_json::from_value(json).unwrap();
            let settings = frontend.image.unwrap();
            assert_eq!(
                settings.preparation_kind(),
                crate::model::contract::ImagePreparationKind::PaddedGrid
            );
            let processor =
                crate::frontend::images::ImageProcessor::load(settings, Default::default())
                    .unwrap();
            assert_eq!(processor.geometry(81, 40).unwrap().tokens, 3);
        }
    }

    #[test]
    fn serialized_area_budget_profile_selects_only_image_preparation() {
        // Field 11 adds the area-budget profile without changing any preceding profile tag.
        let encoded = wire::FrontendSettings {
            tokenizer: Some(wire::TokenizerSettings::default()),
            image: Some(wire::ImageSettings {
                profile: Some(wire::image_settings::Profile::AreaBudget(
                    wire::AreaBudgetImageSettings {
                        patch_size: 16,
                        pooling_kernel_size: 3,
                        max_soft_tokens: 280,
                    },
                )),
            }),
            eos_token_ids: vec![1],
            ..Default::default()
        }
        .encode_to_vec();
        let decoded = wire::FrontendSettings::decode(encoded.as_slice()).unwrap();
        let json = frontend_settings(decoded).unwrap();
        assert_eq!(
            json["image"],
            serde_json::json!({"area_budget": {
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "max_soft_tokens": 280,
            }})
        );
        assert_eq!(json["prompt_encoder"], 0);
        #[cfg(feature = "server")]
        {
            let frontend: crate::frontend::FrontendSettings = serde_json::from_value(json).unwrap();
            let settings = frontend.image.unwrap();
            assert_eq!(
                settings.preparation_kind(),
                crate::model::contract::ImagePreparationKind::AreaBudget
            );
            let processor = crate::frontend::images::ImageProcessor::load(
                settings,
                crate::frontend::images::ImageLimits {
                    patches_per_feature: 9,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(processor.geometry(672, 672).unwrap().tokens, 256);
        }
    }

    #[test]
    fn prompt_encoder_round_trip_preserves_explicit_image_token_and_rejects_unknown_encoder() {
        for encoder in [1, 2, 3] {
            let value = wire::FrontendSettings {
                tokenizer: Some(wire::TokenizerSettings::default()),
                eos_token_ids: vec![1],
                prompt_encoder: encoder,
                image_placeholder_token_id: Some(129264),
                ..Default::default()
            };
            let decoded = wire::FrontendSettings::decode(value.encode_to_vec().as_slice()).unwrap();
            let json = frontend_settings(decoded).unwrap();
            assert_eq!(json["prompt_encoder"], encoder);
            assert_eq!(json["image_placeholder_token_id"], 129264);
            #[cfg(feature = "server")]
            {
                let frontend: crate::frontend::FrontendSettings =
                    serde_json::from_value(json).unwrap();
                assert_eq!(frontend.prompt_encoder as i32, encoder);
                assert_eq!(frontend.image_placeholder_token_id, Some(129264));
            }
        }
        let error = frontend_settings(wire::FrontendSettings {
            prompt_encoder: 37,
            ..Default::default()
        })
        .unwrap_err();
        assert!(error.to_string().contains("unsupported prompt encoder"));
    }

    #[test]
    fn image_contract_contains_only_the_selected_profile() {
        let value = wire::FrontendSettings {
            template_encoding: 0,
            prompt_encoder: 0,
            image_placeholder_token_id: None,
            tokenizer: Some(wire::TokenizerSettings::default()),
            eos_token_ids: vec![1],
            image: Some(wire::ImageSettings {
                profile: Some(wire::image_settings::Profile::Deepseek4(wire::Empty {})),
            }),
        };
        let json = frontend_settings(value).unwrap();
        assert_eq!(json["image"], serde_json::json!({"deepseek4": {}}));
        #[cfg(feature = "server")]
        {
            let frontend: crate::frontend::FrontendSettings = serde_json::from_value(json).unwrap();
            let _ = crate::frontend::images::ImageProcessor::load(
                frontend.image.unwrap(),
                Default::default(),
            )
            .unwrap();
        }
    }
    #[test]
    fn serialized_scored_prefill_preserves_operation_and_prompt_target_values() {
        // GraphContract(kind=12) and ValueBinding(source=39) predate packed rounds.
        let graph = wire::GraphContract::decode(
            b"\x0a\x05score\x12\x0d\x0a\x07targets\x10\x27\x18\x04\x40\x0c".as_slice(),
        )
        .unwrap();
        let contract: crate::model::contract::GraphContract =
            serde_json::from_value(serde_json::to_value(graph).unwrap()).unwrap();
        assert_eq!(
            contract.kind,
            crate::model::contract::GraphOperation::ScoredPrefill
        );
        assert_eq!(
            contract.inputs[0].source,
            crate::model::contract::ValueSource::PromptTargetToken
        );
        assert_eq!(
            contract.inputs[0].indexing,
            crate::model::contract::InputIndexing::PackedToken
        );
        assert!(contract.inputs[0].parameter.is_empty());
        let execution =
            wire::ExecutionGraph::decode(b"\x12\x0escored_prefill\x20\x01\x28\x40".as_slice())
                .unwrap();
        assert_eq!(
            crate::execution::GraphKind::try_from(execution.kind.as_str()).unwrap(),
            crate::execution::GraphKind::ScoredPrefill
        );
        assert_eq!(execution.draft_tokens, None);
        assert_eq!(execution.packed_tokens(), 64);
    }

    #[test]
    fn core_parameter_declarations_and_bindings_round_trip_additively() {
        let contract = wire::ModelContract {
            version: 3,
            core_parameters: vec![
                wire::CoreParameter {
                    name: "gain".into(),
                    default_value: Some(0.),
                    range: Some(wire::CoreParameterRange {
                        min: Some(0.),
                        max: Some(1.),
                    }),
                },
                wire::CoreParameter {
                    name: "residual_gain".into(),
                    default_value: Some(0.25),
                    range: None,
                },
            ],
            graphs: vec![wire::GraphContract {
                inputs: vec![wire::ValueBinding {
                    buffer: "request_gain".into(),
                    source: 43,
                    indexing: 3,
                    parameter: "gain".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let restored = wire::ModelContract::decode(contract.encode_to_vec().as_slice()).unwrap();
        assert_eq!(restored, contract);
        validate_core_parameter_declarations(&restored).unwrap();
        let binding: crate::model::contract::ValueBinding = serde_json::from_value(
            serde_json::to_value(&restored.graphs[0].inputs[0]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            binding.source,
            crate::model::contract::ValueSource::CoreParameter
        );
        assert_eq!(binding.parameter, "gain");

        let previous = wire::ModelContract::decode(b"\x08\x03".as_slice()).unwrap();
        assert_eq!(previous.version, 3);
        assert!(previous.core_parameters.is_empty());
        validate_core_parameter_declarations(&previous).unwrap();

        for invalid_contract in [
            wire::ModelContract {
                version: 3,
                core_parameters: vec![wire::CoreParameter {
                    name: "gain".into(),
                    default_value: None,
                    range: None,
                }],
                ..Default::default()
            },
            wire::ModelContract {
                version: 3,
                core_parameters: vec![wire::CoreParameter {
                    name: "gain".into(),
                    default_value: Some(0.5),
                    range: Some(wire::CoreParameterRange {
                        min: Some(0.0),
                        max: None,
                    }),
                }],
                ..Default::default()
            },
            wire::ModelContract {
                version: 3,
                core_parameters: vec![wire::CoreParameter {
                    name: "gain".into(),
                    default_value: Some(2.0),
                    range: Some(wire::CoreParameterRange {
                        min: Some(0.0),
                        max: Some(1.0),
                    }),
                }],
                ..Default::default()
            },
            wire::ModelContract {
                version: 3,
                core_parameters: vec![wire::CoreParameter {
                    name: "gain".into(),
                    default_value: Some(f32::NAN),
                    range: None,
                }],
                ..Default::default()
            },
        ] {
            assert!(validate_core_parameter_declarations(&invalid_contract).is_err());
        }
    }

    #[test]
    fn serialized_terminal_prefill_preserves_operation_and_kind() {
        // GraphContract(graph="terminal", kind=14)
        let graph = wire::GraphContract::decode(b"\x0a\x08terminal\x40\x0e".as_slice()).unwrap();
        let contract: crate::model::contract::GraphContract =
            serde_json::from_value(serde_json::to_value(graph).unwrap()).unwrap();
        assert_eq!(
            contract.kind,
            crate::model::contract::GraphOperation::TerminalPrefill
        );
        // ExecutionGraph(kind="terminal_prefill", batch_capacity=1, token_capacity=256)
        let execution = wire::ExecutionGraph::decode(
            b"\x12\x10terminal_prefill\x20\x01\x28\x80\x02".as_slice(),
        )
        .unwrap();
        assert_eq!(
            crate::execution::GraphKind::try_from(execution.kind.as_str()).unwrap(),
            crate::execution::GraphKind::TerminalPrefill
        );
        assert_eq!(execution.draft_tokens, None);
        assert_eq!(execution.packed_tokens(), 256);
    }

    #[test]
    fn unified_generation_rejects_removed_operations_and_preserves_geometry() {
        for operation in [0, 10, 11, 13, 99] {
            assert!(crate::model::contract::GraphOperation::try_from(operation).is_err());
        }
        for kind in ["proposal", "verification", "packed_speculative"] {
            assert!(crate::execution::GraphKind::try_from(kind).is_err());
        }
        let graph = wire::ExecutionGraph {
            kind: "speculative".into(), batch_capacity: 32, token_capacity: 6,
            draft_tokens: Some(7), verify_tokens: Some(6), packed_token_capacity: 128,
            draft_source: 1, ..Default::default()
        };
        let restored = wire::ExecutionGraph::decode(graph.encode_to_vec().as_slice()).unwrap();
        assert_eq!((restored.draft_tokens, restored.verify_tokens, restored.packed_token_capacity),
            (Some(7), Some(6), 128));
    }

    #[test]
    fn completion_capacity_wire_default_and_positive_values_roundtrip() {
        for capacity in [0u32, 1, 8, 16, 33, 65] {
            let execution = wire::Execution { abi_version: 6, completion_token_capacity: capacity,
                ..Default::default() };
            let restored = wire::Execution::decode(execution.encode_to_vec().as_slice()).unwrap();
            assert_eq!(restored.completion_token_capacity, capacity);
            assert_eq!(crate::execution::resolve_completion_token_capacity(restored.completion_token_capacity),
                if capacity == 0 { 8 } else { capacity as usize });
        }
    }

    #[test]
    fn startup_tuning_metadata_roundtrips_physical_and_semantic_bindings() {
        let binding = wire::TunedBinding { buffer: "winner".into(), tuning_graph: "tune".into() };
        let execution = wire::Execution {
            tuning_graphs: vec![wire::TuningGraph {
                name: "tune".into(), outputs: vec!["winner".into()], status_buffer: "status".into(),
            }],
            graphs: vec![wire::ExecutionGraph { tuned_bindings: vec![binding.clone()], ..Default::default() }],
            ..Default::default()
        };
        let restored = wire::Execution::decode(execution.encode_to_vec().as_slice()).unwrap();
        assert_eq!(restored, execution);
        let semantic = wire::GraphContract { kind: 5, tuned_bindings: vec![binding], ..Default::default() };
        let restored = wire::GraphContract::decode(semantic.encode_to_vec().as_slice()).unwrap();
        let contract: crate::model::contract::GraphContract =
            serde_json::from_value(serde_json::to_value(restored).unwrap()).unwrap();
        assert_eq!(contract.tuned_bindings[0].buffer, "winner");
        assert_eq!(contract.tuned_bindings[0].tuning_graph, "tune");
    }

    #[test]
    fn unknown_prepared_contract_versions_are_rejected() {
        for version in [0, 4, u32::MAX] {
            let value = wire::ServingContract { model_contract: Some(wire::ModelContract {
                version, ..Default::default()
            }), ..Default::default() };
            assert!(serving_contract(value, 4).unwrap_err().to_string().contains("re-export"));
        }
    }

    #[test]
    fn grammar_delivery_protobuf_roundtrips_and_validates_memory_and_graph_contract() {
        use super::super::format::{Allocation, Context, Core, Memory};
        let gd = wire::GrammarDelivery {
            mailbox_buffer: "grammar_mailbox".into(),
            row_mask_index_buffer: "grammar_row_mask_index".into(),
            masks_buffer: "grammar_masks".into(),
            ready_event: "grammar_ready".into(),
            max_packed_rows: 16,
            mask_words: 8,
            commit_token_capacity: 8,
            readiness_interval: Some(0),
        };
        let exec = wire::Execution {
            abi_version: 6,
            max_active: 4,
            grammar_delivery: Some(gd.clone()),
            graphs: vec![wire::ExecutionGraph {
                name: "spec".into(),
                kind: "speculative".into(),
                grammar_delivery: true,
                ..Default::default()
            }],
            ..Default::default()
        };
        let restored = wire::Execution::decode(exec.encode_to_vec().as_slice()).unwrap();
        assert_eq!(restored.grammar_delivery, Some(gd));
        assert!(restored.graphs[0].grammar_delivery);

        let mb_bytes = crate::grammar_delivery::mailbox_bytes(4, 8).unwrap();
        let make = |mailbox_memory: Memory, with_gd: bool, graph_gd: bool| -> (Core, wire::Execution) {
            let execution = wire::Execution {
                abi_version: 6,
                completion_token_capacity: 8,
                max_active: 4,
                input_frame_bytes: 16,
                buffers: vec![
                    wire::Buffer {
                        name: "grammar_mailbox".into(),
                        reference: Some(wire::Reference {
                            allocation: "mb_alloc".into(),
                            offset: 0,
                        }),
                        nbytes: mb_bytes as u64,
                        dtype: "int64".into(),
                        shape: vec![(mb_bytes / 8) as u64],
                        strides: vec![1],
                    },
                    wire::Buffer {
                        name: "grammar_row_mask_index".into(),
                        reference: Some(wire::Reference {
                            allocation: "dev_alloc".into(),
                            offset: 0,
                        }),
                        nbytes: 16 * 4,
                        dtype: "int32".into(),
                        shape: vec![16],
                        strides: vec![1],
                    },
                    wire::Buffer {
                        name: "grammar_masks".into(),
                        reference: Some(wire::Reference {
                            allocation: "dev_alloc".into(),
                            offset: 128,
                        }),
                        nbytes: 16 * 8 * 4,
                        dtype: "int32".into(),
                        shape: vec![16, 8],
                        strides: vec![8, 1],
                    },
                ],
                graphs: vec![wire::ExecutionGraph {
                    name: "spec".into(),
                    kind: "speculative".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: 2,
                    token_capacity: 8,
                    packed_token_capacity: 16,
                    draft_tokens: Some(7),
                    verify_tokens: Some(8),
                    draft_source: 1,
                    grammar_delivery: graph_gd,
                    ..Default::default()
                }],
                grammar_delivery: with_gd.then(|| wire::GrammarDelivery {
                    mailbox_buffer: "grammar_mailbox".into(),
                    row_mask_index_buffer: "grammar_row_mask_index".into(),
                    masks_buffer: "grammar_masks".into(),
                    ready_event: "grammar_ready".into(),
                    max_packed_rows: 16,
                    mask_words: 8,
                    commit_token_capacity: 8,
                    readiness_interval: None,
                }),
                ..Default::default()
            };
            let core = Core {
                resources: std::collections::HashMap::new(),
                architecture: [12, 0],
                allocations: vec![
                    Allocation {
                        name: "mb_alloc".into(),
                        nbytes: mb_bytes,
                        alignment: 64,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: mailbox_memory,
                        sizing: None,
                    },
                    Allocation {
                        name: "dev_alloc".into(),
                        nbytes: 4096,
                        alignment: 64,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: Memory::Device,
                        sizing: None,
                    },
                ],
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: Some(execution.clone()),
                context: Context {
                    limits: vec![],
                    cache: 0,
                    flags: 0,
                },
                events: vec!["grammar_ready".into()],
                external_extents: vec![],
                strided_initializers: vec![],
            };
            (core, execution)
        };

        let (c_ok, e_ok) = make(Memory::MappedHost, true, true);
        assert!(validate_grammar_delivery(&c_ok, &e_ok).is_ok());
        let (c_dev, e_dev) = make(Memory::Device, true, true);
        assert!(validate_grammar_delivery(&c_dev, &e_dev).is_err());
        let (c_missing, e_missing) = make(Memory::MappedHost, false, true);
        assert!(validate_grammar_delivery(&c_missing, &e_missing).is_err());
    }

    #[cfg(feature = "server")]
    #[test]
    fn serialized_tag_parsers_keep_existing_ids_defaults_and_serving_behavior() {
        use crate::model::contract::{FrontendContract, ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputConfig as TaggedConfig;
        use crate::output::{Input, OutputConfig, OutputPipeline, Termination};
        use crate::server::output::Accumulator;
        for (kind, expected, payload) in [
            (
                1,
                ToolParserKind::QwenCoder,
                "<tool_call><function=lookup></function></tool_call>",
            ),
            (
                2,
                ToolParserKind::GlmArgumentTags,
                "<tool_call>lookup</tool_call>",
            ),
            (
                3,
                ToolParserKind::Dsml,
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"></｜DSML｜invoke></｜DSML｜tool_calls>",
            ),
        ] {
            let tool = wire::ToolParser::decode(&[0x08, kind][..]).unwrap();
            let reason =
                wire::ReasoningParser::decode(&b"\x08\x01\x12\x07<think>\x1a\x08</think>"[..])
                    .unwrap();
            let value = wire::FrontendContract {
                tools: Some(tool),
                reasoning: Some(reason),
                assistant_marker: "assistant".into(),
                ..Default::default()
            };
            let syntax: FrontendContract =
                serde_json::from_value(serde_json::to_value(value).unwrap()).unwrap();
            assert_eq!(syntax.tools.as_ref().unwrap().kind, expected);
            assert_eq!(syntax.tools.as_ref().unwrap().wrapping_newlines, 0);
            assert_eq!(
                syntax.reasoning.as_ref().unwrap().kind,
                ReasoningParserKind::ThinkTags
            );
            let mut parser = OutputPipeline::new(OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    tools: vec![serde_json::json!({"function":{"name":"lookup"}})],
                },
            });
            let mut output = Accumulator::new("core".into());
            let text = format!("plan</think>{payload}");
            for character in text.chars() {
                output
                    .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            assert_eq!(output.message()["reasoning_content"], "plan");
            assert_eq!(
                output.message()["tool_calls"][0]["function"]["name"],
                "lookup"
            );
        }
        assert_eq!(
            ToolParserKind::try_from(wire::ToolParser::decode(&[0x08, 4][..]).unwrap().kind)
                .unwrap(),
            ToolParserKind::Xtml
        );
        assert_eq!(
            ReasoningParserKind::try_from(
                wire::ReasoningParser::decode(&[0x08, 2][..]).unwrap().kind
            )
            .unwrap(),
            ReasoningParserKind::XtmlThink
        );
        assert_eq!(
            ToolParserKind::try_from(wire::ToolParser::decode(&[0x08, 6][..]).unwrap().kind)
                .unwrap(),
            ToolParserKind::GemmaCall
        );
        assert_eq!(
            ReasoningParserKind::try_from(
                wire::ReasoningParser::decode(&[0x08, 4][..]).unwrap().kind
            )
            .unwrap(),
            ReasoningParserKind::ChannelThought
        );
        assert_eq!(
            ToolParserKind::try_from(wire::ToolParser::decode(&[0x08, 9][..]).unwrap().kind)
                .unwrap(),
            ToolParserKind::TaggedJson
        );
        let tagged = wire::ToolParser::decode(
            &b"\x08\x09\x22\x07<ctrl3>\x2a\x07<ctrl4>"[..],
        )
        .unwrap();
        assert_eq!(tagged.open, "<ctrl3>");
        assert_eq!(tagged.close, "<ctrl4>");
        assert!(tagged.args_marker.is_empty());
        assert!(tagged.call_id_marker.is_empty());

        // Existing JSON contracts without args_marker/call_id_marker still deserialize into wire::ToolParser.
        let legacy_json: wire::ToolParser = serde_json::from_value(serde_json::json!({
            "kind": 1,
            "wrapping_newlines": 0,
            "tag_separator": ""
        }))
        .unwrap();
        assert_eq!(legacy_json.kind, 1);
        assert!(legacy_json.open.is_empty() && legacy_json.args_marker.is_empty() && legacy_json.call_id_marker.is_empty());

        // DelimitedArgsJson JSON round-trips through wire::ToolParser and protobuf wire encoding.
        let delimited_json: wire::ToolParser = serde_json::from_value(serde_json::json!({
            "kind": 10,
            "wrapping_newlines": 0,
            "tag_separator": "",
            "open": "[TOOL_CALLS]",
            "args_marker": "[ARGS]",
            "call_id_marker": "[CALL_ID]"
        }))
        .unwrap();
        let encoded = delimited_json.encode_to_vec();
        let decoded = wire::ToolParser::decode(encoded.as_slice()).unwrap();
        assert_eq!(ToolParserKind::try_from(decoded.kind).unwrap(), ToolParserKind::DelimitedArgsJson);
        assert_eq!(decoded.open, "[TOOL_CALLS]");
        assert!(decoded.close.is_empty());
        assert_eq!(decoded.args_marker, "[ARGS]");
        assert_eq!(decoded.call_id_marker, "[CALL_ID]");

        assert!(ToolParserKind::try_from(wire::ToolParser::decode(&[][..]).unwrap().kind).is_err());
        let syntax: FrontendContract = serde_json::from_value(
            serde_json::to_value(wire::FrontendContract {
                assistant_marker: "assistant".into(),
                ..Default::default()
            })
            .unwrap(),
        )
        .unwrap();
        assert!(syntax.tools.is_none() && syntax.reasoning.is_none());
    }
}

/// Adapt one authenticated payload-core rank into the loader's runtime description.
///
/// Payload identity and binding are already authenticated by `core::protection`; this function
/// only translates validated payload-relative records into the resource keys and data spans the
/// shared loader consumes. Every resource key it creates names an open container and a byte range
/// the caller resolved, so reads never depend on a persisted logical-file layout.
pub(super) fn payload_rank(
    rank: &payload::RankBody,
    architecture: [i32; 2],
    placements: &Placements,
) -> Result<Core> {
    let mut resources: HashMap<String, wire::Span> = HashMap::new();
    let mut span_for = |key: String, use_: &payload::PayloadUse| -> Result<String> {
        let slice = use_
            .slice
            .as_ref()
            .ok_or_else(|| invalid("payload use has no slice"))?;
        let placement = placements
            .get(slice.payload_id.as_slice())
            .ok_or_else(|| invalid("bound payload has no physical placement"))?;
        let offset = placement
            .offset
            .checked_add(slice.offset)
            .ok_or_else(|| invalid("payload placement offset overflow"))?;
        if slice
            .offset
            .checked_add(slice.nbytes)
            .is_none_or(|end| end > placement.nbytes)
        {
            return Err(invalid("payload slice exceeds its placed payload"));
        }
        resources.insert(
            key.clone(),
            wire::Span {
                filename: placement.token.clone(),
                offset,
                nbytes: slice.nbytes,
            },
        );
        Ok(key)
    };

    let mut allocations = Vec::with_capacity(rank.allocations.len());
    let mut by_allocation: HashMap<&str, Vec<(u64, u64, Source)>> = HashMap::new();
    for (index, initializer) in rank.initializers.iter().enumerate() {
        let use_ = initializer
            .source
            .as_ref()
            .ok_or_else(|| invalid("initializer has no source"))?;
        let slice = use_
            .slice
            .as_ref()
            .ok_or_else(|| invalid("initializer source has no slice"))?;
        let key = span_for(format!("initializer/{index}"), use_)?;
        by_allocation
            .entry(initializer.allocation.as_str())
            .or_default()
            .push((
                initializer.destination_offset,
                slice.nbytes,
                Source {
                    resource: key,
                    offset: 0,
                    nbytes: slice.nbytes,
                },
            ));
    }
    for allocation in &rank.allocations {
        let mut spans = by_allocation
            .remove(allocation.name.as_str())
            .unwrap_or_default();
        spans.sort_by_key(|(offset, _, _)| *offset);
        allocations.push(Allocation {
            name: allocation.name.clone(),
            nbytes: size(allocation.nbytes)?,
            alignment: size(allocation.alignment)?,
            file: None,
            data_spans: spans
                .iter()
                .map(|(offset, nbytes, _)| Ok([size(*offset)?, size(*nbytes)?]))
                .collect::<Result<Vec<_>>>()?,
            sources: spans.into_iter().map(|(_, _, source)| source).collect(),
            relocations: convert(allocation.relocations.clone(), relocation)?,
            address: allocation.address,
            memory: match wire::Memory::try_from(allocation.memory) {
                Ok(wire::Memory::Device) => Memory::Device,
                Ok(wire::Memory::MappedHost) => Memory::MappedHost,
                Ok(wire::Memory::Peer) => Memory::Peer,
                Err(_) => return Err(invalid("unknown protobuf memory kind")),
            },
            sizing: allocation.sizing.clone(),
        });
    }

    let mut executable_keys = Vec::with_capacity(rank.resources.len());
    for resource in &rank.resources {
        let use_ = payload::PayloadUse {
            slice: resource.stored.clone(),
            role: payload::PayloadRole::Kernels as i32,
        };
        executable_keys.push(span_for(
            format!("executable/{}", resource.resource_id),
            &use_,
        )?);
    }

    let mut modules = Vec::with_capacity(rank.modules.len());
    for (module_index, module) in rank.modules.iter().enumerate() {
        let cubin = executable_keys
            .get(module.cubin as usize)
            .ok_or_else(|| invalid("module cubin reference is outside the rank"))?
            .clone();
        let mut globals = Vec::with_capacity(module.globals.len());
        for (global_index, global) in module.globals.iter().enumerate() {
            let contents = global
                .contents
                .as_ref()
                .ok_or_else(|| invalid("module global has no contents"))?;
            // Structural indices, not names: bounded names may contain any separator character,
            // so string concatenation could collide two distinct globals.
            let key = span_for(format!("global/{module_index}/{global_index}"), contents)?;
            globals.push(Global {
                symbol: global.symbol.clone(),
                file: key,
                nbytes: size(global.nbytes)?,
                relocations: convert(global.relocations.clone(), relocation)?,
            });
        }
        modules.push(Module {
            name: module.name.clone(),
            file: cubin,
            globals,
        });
    }

    let functions = rank
        .functions
        .iter()
        .enumerate()
        .map(|(id, function)| {
            Ok(Function {
                id,
                module: function.module.clone(),
                symbol: function.symbol.clone(),
                parameter_sizes: convert(function.parameter_sizes.clone(), size)?,
                attributes: function
                    .attributes
                    .iter()
                    .map(|value| [value.id, value.value])
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let graphs = rank
        .graphs
        .iter()
        .map(|graph| {
            Ok(Graph {
                name: graph.name.clone(),
                flags: graph.flags,
                resource: executable_keys
                    .get(graph.resource as usize)
                    .ok_or_else(|| invalid("graph resource reference is outside the rank"))?
                    .clone(),
                node_count: size(graph.node_count)?,
                edge_count: size(graph.edge_count)?,
                functions: convert(graph.functions.clone(), size)?,
                min_compute_sms: graph.min_compute_sms,
                max_cluster_size: graph.max_cluster_size,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut external_extents = Vec::with_capacity(rank.external_extents.len());
    for (table_index, table) in rank.external_extents.iter().enumerate() {
        let dir_use = table
            .directory
            .as_ref()
            .ok_or_else(|| invalid("external extent table lacks a directory payload"))?;
        let directory = span_for(format!("extents/{table_index}/directory"), dir_use)?;
        let mut segments = Vec::with_capacity(table.segments.len());
        for (seg_index, seg_use) in table.segments.iter().enumerate() {
            segments.push(span_for(
                format!("extents/{table_index}/segment/{seg_index}"),
                seg_use,
            )?);
        }
        external_extents.push(ExternalExtentTable {
            channel: table.channel.clone(),
            segments,
            directory,
        });
    }

    let mut strided_initializers = Vec::with_capacity(rank.strided_initializers.len());
    for (strided_index, strided) in rank.strided_initializers.iter().enumerate() {
        let source_use = strided
            .source
            .as_ref()
            .ok_or_else(|| invalid("strided initializer has no source"))?;
        let resource = span_for(format!("strided/{strided_index}"), source_use)?;
        let mut fields = Vec::with_capacity(strided.fields.len());
        for field in &strided.fields {
            let (inner_count, inner_src_stride, inner_dst_stride) =
                crate::core::schema::normalize_strided_inner(
                    field.nbytes,
                    field.inner_count,
                    field.inner_source_stride,
                    field.inner_destination_stride,
                )
                .ok_or_else(|| invalid("strided initializer field inner geometry is invalid"))?;
            let (inner_source_stride, inner_destination_stride) = if inner_count == 1 {
                (0, 0)
            } else {
                (size(inner_src_stride)?, size(inner_dst_stride)?)
            };
            fields.push(StridedField {
                allocation: field.allocation.clone(),
                destination_offset: size(field.destination_offset)?,
                destination_stride: size(field.destination_stride)?,
                source_offset: size(field.source_offset)?,
                nbytes: size(field.nbytes)?,
                inner_count: size(inner_count)?,
                inner_source_stride,
                inner_destination_stride,
            });
        }
        strided_initializers.push(StridedInitializer {
            resource,
            offset: 0,
            record_stride: size(strided.record_stride)?,
            record_count: size(strided.record_count)?,
            fields,
        });
    }

    let context = rank
        .context
        .clone()
        .ok_or_else(|| invalid("rank has no CUDA context description"))?;
    let mut execution = rank.execution.clone();
    normalize_execution(&mut execution)?;
    let core = Core {
        resources,
        architecture,
        allocations,
        modules,
        functions,
        graphs,
        reservations: convert(rank.reservations.clone(), |value| {
            Ok(Reservation {
                address: value.address,
                nbytes: size(value.nbytes)?,
            })
        })?,
        execution,
        context: Context {
            flags: context.flags,
            cache: context.cache,
            limits: convert(context.limits, |value| {
                Ok([size(value.id)?, size(value.value)?])
            })?,
        },
        events: rank.events.clone(),
        external_extents,
        strided_initializers,
    };
    Ok(core)
}

#[cfg(test)]
mod payload_tests {
    use super::*;

    fn placement(token: &str, offset: u64, nbytes: u64) -> Placement {
        Placement {
            token: token.into(),
            offset,
            nbytes,
        }
    }
    fn use_of(id: u8, offset: u64, nbytes: u64) -> payload::PayloadUse {
        payload::PayloadUse {
            slice: Some(payload::PayloadSlice {
                payload_id: vec![id; 32],
                offset,
                nbytes,
            }),
            role: payload::PayloadRole::Weights as i32,
        }
    }

    fn rank() -> payload::RankBody {
        payload::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(wire::Context::default()),
            reservations: vec![wire::Reservation {
                address: 0x1000_0000,
                nbytes: 8192,
            }],
            allocations: vec![payload::Allocation {
                name: "weights".into(),
                nbytes: 8192,
                alignment: 4096,
                address: Some(0x1000_0000),
                memory: wire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            // Deliberately out of destination order and drawn from two different payloads: the
            // adapter must order destinations and keep each source exact.
            initializers: vec![
                payload::Initializer {
                    allocation: "weights".into(),
                    destination_offset: 4096,
                    source: Some(use_of(2, 16, 4096)),
                },
                payload::Initializer {
                    allocation: "weights".into(),
                    destination_offset: 0,
                    source: Some(use_of(1, 0, 4096)),
                },
            ],
            payloads: vec![],
            resources: vec![payload::ExecutableResource {
                resource_id: 9,
                kind: payload::ExecutableKind::Graph as i32,
                stored: Some(payload::PayloadSlice {
                    payload_id: vec![3; 32],
                    offset: 0,
                    nbytes: 32,
                }),
                decoded_nbytes: 16,
                chunk_nbytes: 4 << 20,
                chunk_sha256: vec![vec![0; 32]],
            }],
            modules: vec![payload::Module {
                name: "model".into(),
                cubin: 0,
                globals: vec![payload::ModuleGlobal {
                    symbol: "constant".into(),
                    nbytes: 8,
                    contents: Some(payload::PayloadUse {
                        slice: Some(payload::PayloadSlice {
                            payload_id: vec![4; 32],
                            offset: 8,
                            nbytes: 8,
                        }),
                        role: payload::PayloadRole::InitialState as i32,
                    }),
                    relocations: vec![],
                }],
            }],
            functions: vec![payload::Function {
                module: "model".into(),
                symbol: "kernel".into(),
                parameter_sizes: vec![8, 8],
                attributes: vec![],
            }],
            graphs: vec![payload::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 0,
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            events: vec!["ready".into()],
            peers: vec![],
            execution: None,
            roce: None,
            prepared_weights: None,
            compressed_prepared_weights: None,
            external_extents: vec![],
            strided_initializers: vec![],
        }
    }

    #[test]
    fn payload_rank_keeps_every_initializer_source_exact() {
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 100, 4096)),
            (vec![2u8; 32], placement("weights-b", 200, 8192)),
            (vec![3u8; 32], placement("graphs", 4096, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        let core = payload_rank(&rank(), [12, 0], &placements).unwrap();
        core.validate().unwrap();
        let allocation = &core.allocations[0];
        assert!(allocation.is_payload_bound());
        assert!(allocation.file.is_none());
        assert_eq!(allocation.data_spans, vec![[0, 4096], [4096, 4096]]);
        assert_eq!(
            allocation.sources,
            vec![
                Source {
                    resource: "initializer/1".into(),
                    offset: 0,
                    nbytes: 4096,
                },
                Source {
                    resource: "initializer/0".into(),
                    offset: 0,
                    nbytes: 4096,
                },
            ]
        );
        let first = &core.resources["initializer/1"];
        assert_eq!(
            (first.filename.as_str(), first.offset, first.nbytes),
            ("weights-a", 100, 4096)
        );
        let second = &core.resources["initializer/0"];
        // Payload-relative slice offsets add to the container-relative placement.
        assert_eq!(
            (second.filename.as_str(), second.offset, second.nbytes),
            ("weights-b", 216, 4096)
        );
        let executable = &core.resources["executable/9"];
        assert_eq!(
            (executable.filename.as_str(), executable.offset),
            ("graphs", 4096)
        );
        assert_eq!(core.modules[0].file, "executable/9");
        assert_eq!(core.modules[0].globals[0].file, "global/0/0");
        assert_eq!(core.resources["global/0/0"].offset, 8);
        assert_eq!(core.graphs[0].resource, "executable/9");
        assert_eq!(core.graphs[0].functions, vec![0]);
        assert_eq!(core.functions[0].parameter_sizes, vec![8, 8]);
        assert_eq!(core.context.limits.len(), 0);
        assert_eq!(core.events, vec!["ready".to_string()]);
    }

    #[test]
    fn module_global_keys_do_not_depend_on_name_concatenation() {
        let mut body = rank();
        body.modules = vec![
            payload::Module {
                name: "a".into(),
                cubin: 0,
                globals: vec![payload::ModuleGlobal {
                    symbol: "b:c".into(),
                    nbytes: 8,
                    contents: Some(payload::PayloadUse {
                        slice: Some(payload::PayloadSlice {
                            payload_id: vec![4; 32],
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: payload::PayloadRole::InitialState as i32,
                    }),
                    relocations: vec![],
                }],
            },
            payload::Module {
                name: "a:b".into(),
                cubin: 0,
                globals: vec![payload::ModuleGlobal {
                    symbol: "c".into(),
                    nbytes: 8,
                    contents: Some(payload::PayloadUse {
                        slice: Some(payload::PayloadSlice {
                            payload_id: vec![4; 32],
                            offset: 8,
                            nbytes: 8,
                        }),
                        role: payload::PayloadRole::InitialState as i32,
                    }),
                    relocations: vec![],
                }],
            },
        ];
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 100, 4096)),
            (vec![2u8; 32], placement("weights-b", 200, 8192)),
            (vec![3u8; 32], placement("graphs", 0, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        let core = payload_rank(&body, [12, 0], &placements).unwrap();
        assert_eq!(core.modules[0].globals[0].file, "global/0/0");
        assert_eq!(core.modules[1].globals[0].file, "global/1/0");
        assert_eq!(core.resources["global/0/0"].offset, 0);
        assert_eq!(core.resources["global/1/0"].offset, 8);
    }

    #[test]
    fn payload_rank_rejects_slices_without_a_placement() {
        let placements = Placements::from([(vec![1u8; 32], placement("weights-a", 0, 4096))]);
        assert!(payload_rank(&rank(), [12, 0], &placements).is_err());
    }

    #[test]
    fn payload_rank_rejects_a_slice_past_its_placed_payload() {
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 0, 4096)),
            (vec![2u8; 32], placement("weights-b", 0, 4096)),
            (vec![3u8; 32], placement("graphs", 0, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        assert!(payload_rank(&rank(), [12, 0], &placements).is_err());
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 0, 4096)),
            (vec![2u8; 32], placement("weights-b", 0, 8192)),
            (vec![3u8; 32], placement("graphs", 0, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        payload_rank(&rank(), [12, 0], &placements).unwrap();
    }

    #[test]
    fn payload_rank_normalizes_zero_packed_token_capacity_for_speculative_graphs() {
        let mut body = rank();
        body.execution = Some(wire::Execution {
            abi_version: 6,
            max_active: 4,
            input_frame_bytes: 64,
            completion_token_capacity: 8,
            graphs: vec![wire::ExecutionGraph {
                name: "spec_b4_w6".into(),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: 4,
                token_capacity: 6,
                draft_tokens: Some(5),
                packed_token_capacity: 0,
                ..Default::default()
            }],
            ..Default::default()
        });
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 0, 4096)),
            (vec![2u8; 32], placement("weights-b", 0, 8192)),
            (vec![3u8; 32], placement("graphs", 0, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        let core = payload_rank(&body, [12, 0], &placements).unwrap();
        let graph = &core.execution.unwrap().graphs[0];
        assert_eq!(graph.packed_token_capacity, 24);
    }

    #[test]
    fn persistent_worker_validation_enforces_schema_bounds_and_cardinality() {
        use prost::Message;
        let base_core = |workers: Vec<wire::PersistentWorker>| {
            let execution = wire::Execution {
                abi_version: 6,
                max_active: 1,
                input_frame_bytes: 64,
                graphs: vec![wire::ExecutionGraph {
                    name: "serve".into(),
                    kind: "decode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: 1,
                    token_capacity: 1,
                    ..Default::default()
                }],
                tuning_graphs: vec![wire::TuningGraph {
                    name: "tune".into(),
                    outputs: vec!["out".into()],
                    status_buffer: "status".into(),
                }],
                persistent_workers: workers,
                ..Default::default()
            };
            Core {
                resources: HashMap::new(),
                events: vec![],
                architecture: [10, 3],
                external_extents: vec![],
                strided_initializers: vec![],
                allocations: vec![
                    Allocation {
                        name: "device_buf".into(),
                        nbytes: 4096,
                        alignment: 256,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: Memory::Device,
                        sizing: None,
                    },
                    Allocation {
                        name: "worker_ctrl".into(),
                        nbytes: 4096,
                        alignment: 4096,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: Some(0x2000_0000_0000),
                        memory: Memory::MappedHost,
                        sizing: None,
                    },
                ],
                modules: vec![],
                functions: vec![],
                graphs: vec![
                    Graph {
                        name: "serve".into(),
                        flags: 0,
                        resource: "serve".into(),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    Graph {
                        name: "tune".into(),
                        flags: 0,
                        resource: "tune".into(),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    Graph {
                        name: "worker_launch".into(),
                        flags: 0,
                        resource: "worker_launch".into(),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    Graph {
                        name: "worker_launch_2".into(),
                        flags: 0,
                        resource: "worker_launch_2".into(),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                ],
                reservations: vec![],
                execution: Some(execution),
                context: Context::default(),
            }
        };
        let valid = wire::PersistentWorker {
            worker_sm_count: 8,
            graph: "worker_launch".into(),
            stop_flag: Some(wire::Reference {
                allocation: "worker_ctrl".into(),
                offset: 0,
            }),
            metrics: None,
            metrics_count: 0,
        };
        // Round-trip through protobuf wire encoding without metrics.
        let encoded = valid.encode_to_vec();
        let decoded = wire::PersistentWorker::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, valid);
        base_core(vec![decoded.clone()]).validate().unwrap();

        // Round-trip with optional mapped-host u64 counters.
        let valid_with_metrics = wire::PersistentWorker {
            metrics: Some(wire::Reference {
                allocation: "worker_ctrl".into(),
                offset: 64,
            }),
            metrics_count: 8,
            ..valid.clone()
        };
        let encoded_metrics = valid_with_metrics.encode_to_vec();
        let decoded_metrics = wire::PersistentWorker::decode(encoded_metrics.as_slice()).unwrap();
        assert_eq!(decoded_metrics, valid_with_metrics);
        base_core(vec![decoded_metrics.clone()]).validate().unwrap();

        // Declaring more than one persistent worker is rejected explicitly.
        let mut second = decoded.clone();
        second.graph = "worker_launch_2".into();
        let err = base_core(vec![decoded.clone(), second])
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("at most one persistent worker"), "{err}");

        for mutation in 0..13 {
            let mut bad = if mutation < 8 {
                decoded.clone()
            } else {
                decoded_metrics.clone()
            };
            match mutation {
                0 => bad.worker_sm_count = 0,
                1 => bad.graph = "missing".into(),
                2 => bad.graph = "serve".into(),
                3 => bad.graph = "tune".into(),
                4 => bad.stop_flag = None,
                5 => bad.stop_flag.as_mut().unwrap().allocation = "device_buf".into(),
                6 => bad.stop_flag.as_mut().unwrap().offset = 2,
                7 => bad.stop_flag.as_mut().unwrap().offset = 4096,
                8 => bad.metrics = None,
                9 => bad.metrics_count = 0,
                10 => bad.metrics.as_mut().unwrap().allocation = "device_buf".into(),
                11 => bad.metrics.as_mut().unwrap().offset = 68,
                _ => bad.metrics.as_mut().unwrap().offset = 4096 - 56,
            }
            assert!(
                base_core(vec![bad]).validate().is_err(),
                "expected mutation {mutation} to fail validation"
            );
        }
    }

    #[test]
    fn legacy_graph_wire_bytes_omitting_sm_bounds_decode_to_zero() {
        use prost::Message;

        // Legacy GraphIndex / payload::Graph wire bytes carrying only tags 1..=6 (omitting
        // additive tags 7 `min_compute_sms` and 8 `max_cluster_size`).
        let legacy_index = wire::GraphIndex {
            name: "decode_b1".into(),
            flags: 8,
            resource: "graphs/decode_b1.bin".into(),
            node_count: 3,
            edge_count: 2,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
        };
        let encoded_index = legacy_index.encode_to_vec();
        let decoded_index = wire::GraphIndex::decode(encoded_index.as_slice()).unwrap();
        assert_eq!(decoded_index.min_compute_sms, 0);
        assert_eq!(decoded_index.max_cluster_size, 0);

        let legacy_payload_graph = payload::Graph {
            name: "decode_b1".into(),
            flags: 8,
            resource: 0,
            node_count: 3,
            edge_count: 2,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
        };
        let encoded_payload = legacy_payload_graph.encode_to_vec();
        let decoded_payload = payload::Graph::decode(encoded_payload.as_slice()).unwrap();
        assert_eq!(decoded_payload.min_compute_sms, 0);
        assert_eq!(decoded_payload.max_cluster_size, 0);

        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 100, 4096)),
            (vec![2u8; 32], placement("weights-b", 200, 8192)),
            (vec![3u8; 32], placement("graphs", 4096, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        let mut body = rank();
        body.graphs = vec![decoded_payload];
        let core = payload_rank(&body, [12, 0], &placements).unwrap();
        assert_eq!(core.graphs.len(), 1);
        assert_eq!(core.graphs[0].min_compute_sms, 0);
        assert_eq!(core.graphs[0].max_cluster_size, 0);

        // Non-zero SM bounds round-trip through payload::Graph into Core.
        let bounded = payload::Graph {
            min_compute_sms: 64,
            max_cluster_size: 16,
            ..legacy_payload_graph
        };
        let encoded_bounded = bounded.encode_to_vec();
        let decoded_bounded = payload::Graph::decode(encoded_bounded.as_slice()).unwrap();
        body.graphs = vec![decoded_bounded];
        let core_bounded = payload_rank(&body, [12, 0], &placements).unwrap();
        assert_eq!(core_bounded.graphs[0].min_compute_sms, 64);
        assert_eq!(core_bounded.graphs[0].max_cluster_size, 16);
    }

    #[test]
    fn payload_rank_decodes_and_validates_2d_and_3d_strided_initializers() {
        let mut body = rank();
        body.initializers.clear();
        body.strided_initializers = vec![
            payload::StridedInitializer {
                source: Some(use_of(1, 0, 2048)),
                record_stride: 512,
                record_count: 4,
                fields: vec![
                    payload::StridedField {
                        allocation: "weights".into(),
                        destination_offset: 0,
                        destination_stride: 512,
                        source_offset: 0,
                        nbytes: 256,
                        inner_count: 0,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                    payload::StridedField {
                        allocation: "weights".into(),
                        destination_offset: 256,
                        destination_stride: 512,
                        source_offset: 256,
                        nbytes: 256,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                ],
            },
            payload::StridedInitializer {
                source: Some(use_of(2, 0, 1024)),
                record_stride: 256,
                record_count: 4,
                fields: vec![payload::StridedField {
                    allocation: "weights".into(),
                    destination_offset: 2048,
                    destination_stride: 512,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 8,
                    inner_source_stride: 32,
                    inner_destination_stride: 64,
                }],
            },
        ];
        let placements = Placements::from([
            (vec![1u8; 32], placement("weights-a", 0, 4096)),
            (vec![2u8; 32], placement("weights-b", 0, 4096)),
            (vec![3u8; 32], placement("graphs", 0, 64)),
            (vec![4u8; 32], placement("globals", 0, 32)),
        ]);
        let core = payload_rank(&body, [12, 0], &placements).unwrap();
        core.validate().unwrap();
        assert_eq!(core.strided_initializers.len(), 2);
        for field in &core.strided_initializers[0].fields {
            assert_eq!(field.inner_count, 1);
            assert_eq!(field.inner_source_stride, 0);
            assert_eq!(field.inner_destination_stride, 0);
        }
        let field_3d = &core.strided_initializers[1].fields[0];
        assert_eq!(field_3d.inner_count, 8);
        assert_eq!(field_3d.inner_source_stride, 32);
        assert_eq!(field_3d.inner_destination_stride, 64);

        // Nonzero inner stride with inner_count <= 1 is rejected during decode.
        for bad_inner_count in [0u64, 1] {
            let mut bad = body.clone();
            bad.strided_initializers[0].fields[0].inner_count = bad_inner_count;
            bad.strided_initializers[0].fields[0].inner_source_stride = 256;
            assert!(payload_rank(&bad, [12, 0], &placements).is_err());
        }

        // Inner stride smaller than nbytes for inner_count > 1 is rejected during decode.
        let mut bad_stride = body;
        bad_stride.strided_initializers[1].fields[0].inner_destination_stride = 16;
        assert!(payload_rank(&bad_stride, [12, 0], &placements).is_err());
    }

    #[test]
    fn kernel_cooperative_grid_policy_decodes_validates_and_preserves_legacy_default() {
        use prost::Message;

        let coop_attr = wire::Attribute {
            id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
            value: Some(wire::Blob {
                data: {
                    let mut bytes = vec![0u8; 64];
                    bytes[0..4].copy_from_slice(&1u32.to_ne_bytes());
                    bytes
                },
                relocations: vec![],
            }),
        };

        let make_wire_node = |policy: i32, with_coop: bool| wire::Node {
            operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                function: 0,
                grid: vec![64, 2, 1],
                block: vec![128, 1, 1],
                shared: 0,
                arguments: vec![],
                attributes: if with_coop { vec![coop_attr.clone()] } else { vec![] },
                cooperative_grid_policy: policy,
            })),
        };

        // Legacy wire bytes omitting tag 7 decode to Unspecified.
        let legacy_bytes = make_wire_node(0, true).encode_to_vec();
        let decoded_legacy = node(wire::Node::decode(legacy_bytes.as_slice()).unwrap()).unwrap();
        assert!(matches!(
            decoded_legacy,
            Node::Kernel {
                cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
                ..
            }
        ));

        // Explicit Fixed and ClampLargestAxis round-trip cleanly.
        for (wire_val, expected) in [
            (
                wire::CooperativeGridPolicy::ClampLargestAxis as i32,
                CooperativeGridPolicy::ClampLargestAxis,
            ),
            (
                wire::CooperativeGridPolicy::Fixed as i32,
                CooperativeGridPolicy::Fixed,
            ),
        ] {
            let bytes = make_wire_node(wire_val, true).encode_to_vec();
            let decoded = node(wire::Node::decode(bytes.as_slice()).unwrap()).unwrap();
            assert!(matches!(
                decoded,
                Node::Kernel {
                    cooperative_grid_policy,
                    ..
                } if cooperative_grid_policy == expected
            ));
        }

        // Unknown enum tag fails closed on decode.
        let bad_policy = node(make_wire_node(99, true)).unwrap_err().to_string();
        assert!(bad_policy.contains("unsupported cooperative grid policy"));

        // Non-cooperative kernel declaring a nonzero policy fails Core::validate_node.
        let core = Core {
            architecture: [12, 0],
            allocations: vec![],
            modules: vec![Module {
                name: "m".into(),
                file: "m.cubin".into(),
                globals: vec![],
            }],
            functions: vec![Function {
                id: 0,
                module: "m".into(),
                symbol: "k".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            events: vec![],
            graphs: vec![],
            reservations: vec![],
            resources: HashMap::new(),
            context: Context {
                flags: 0,
                cache: 0,
                limits: vec![],
            },
            execution: None,
            external_extents: vec![],
            strided_initializers: vec![],
        };
        let valid_fixed = node(make_wire_node(wire::CooperativeGridPolicy::Fixed as i32, true)).unwrap();
        core.validate_node(&valid_fixed).unwrap();

        let invalid_fixed = node(make_wire_node(wire::CooperativeGridPolicy::Fixed as i32, false)).unwrap();
        let err = core.validate_node(&invalid_fixed).unwrap_err().to_string();
        assert!(err.contains("cooperative_grid_policy requires a cooperative kernel launch attribute"));

        let invalid_clamp = node(make_wire_node(
            wire::CooperativeGridPolicy::ClampLargestAxis as i32,
            false,
        ))
        .unwrap();
        assert!(core.validate_node(&invalid_clamp).is_err());
    }

    #[test]
    fn diffusion_frontend_and_optional_sampling_preserve_text_core_strictness() {
        let raw_frontend = wire::FrontendSettings {
            tokenizer: Some(wire::TokenizerSettings::default()),
            eos_token_ids: vec![],
            prompt_encoder: wire::PromptEncoder::PromptRawText as i32,
            ..Default::default()
        };
        // Text cores still reject PromptRawText and empty eos_token_ids.
        assert!(frontend_settings(raw_frontend.clone()).is_err());
        assert!(frontend_settings_for(
            wire::FrontendSettings {
                tokenizer: Some(wire::TokenizerSettings::default()),
                eos_token_ids: vec![],
                prompt_encoder: wire::PromptEncoder::PromptJinja as i32,
                ..Default::default()
            },
            false,
        ).is_err());
        // Diffusion cores accept PromptRawText and empty eos_token_ids.
        let decoded = frontend_settings_for(raw_frontend, true).unwrap();
        assert_eq!(decoded["prompt_encoder"], wire::PromptEncoder::PromptRawText as i32);
        assert_eq!(decoded["eos_token_ids"], serde_json::json!([]));

        // Schema deployment validation allows absent sampling_defaults only for diffusion-only deployments.
        let core_body = payload::CoreBody {
            sampling_defaults: None,
            ..Default::default()
        };
        let rank_commitment = payload::RankCommitment {
            rank: 0,
            body_digest: vec![0x11; 32],
        };
        let text_dep = payload::DeploymentBody {
            deployment_id: "dep-sm120".into(),
            architecture: vec![12, 0],
            ranks: vec![rank_commitment],
            contract: Some(wire::ServingContract {
                model_contract: Some(wire::ModelContract {
                    version: 3,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut catalog = crate::core::schema::Catalog::default();
        assert!(crate::core::schema::validate_deployment(&core_body, &text_dep, &mut catalog).is_err());

        // Stray iteration_bounds without diffusion graphs still classifies as Text and requires sampling_defaults.
        let mut stray_bounds_dep = text_dep.clone();
        stray_bounds_dep
            .contract
            .as_mut()
            .unwrap()
            .model_contract
            .as_mut()
            .unwrap()
            .iteration_bounds = Some(wire::IterationBounds {
            default_steps: 20,
            min_steps: 4,
            max_steps: 50,
        });
        assert_eq!(
            crate::core::schema::deployment_contract_mode(&stray_bounds_dep),
            crate::core::schema::ContractMode::Text
        );
        let mut catalog = crate::core::schema::Catalog::default();
        assert!(
            crate::core::schema::validate_deployment(&core_body, &stray_bounds_dep, &mut catalog)
                .is_err()
        );

        let mut diffusion_dep = stray_bounds_dep.clone();
        diffusion_dep
            .contract
            .as_mut()
            .unwrap()
            .model_contract
            .as_mut()
            .unwrap()
            .graphs = vec![wire::GraphContract {
            graph: "encode_b1".into(),
            kind: wire::GraphOperation::DiffusionEncode as i32,
            ..Default::default()
        }];
        assert_eq!(
            crate::core::schema::deployment_contract_mode(&diffusion_dep),
            crate::core::schema::ContractMode::DiffusionOnly
        );
        let mut catalog = crate::core::schema::Catalog::default();
        crate::core::schema::validate_deployment(&core_body, &diffusion_dep, &mut catalog).unwrap();

        // Omni deployments (both diffusion and text graphs) still require sampling_defaults.
        let mut omni_dep = diffusion_dep;
        omni_dep
            .contract
            .as_mut()
            .unwrap()
            .model_contract
            .as_mut()
            .unwrap()
            .graphs
            .push(wire::GraphContract {
                graph: "decode_b1".into(),
                kind: wire::GraphOperation::Decode as i32,
                ..Default::default()
            });
        assert_eq!(
            crate::core::schema::deployment_contract_mode(&omni_dep),
            crate::core::schema::ContractMode::Omni
        );
        let mut catalog = crate::core::schema::Catalog::default();
        assert!(crate::core::schema::validate_deployment(&core_body, &omni_dep, &mut catalog).is_err());
    }

    #[test]
    fn diffusion_vision_value_sources_round_trip_through_protobuf() {
        use prost::Message as _;

        let graph = wire::GraphContract {
            graph: "encode_b1".into(),
            kind: wire::GraphOperation::DiffusionEncode as i32,
            inputs: vec![
                wire::ValueBinding {
                    buffer: "prefill_positions".into(),
                    source: wire::ValueSource::PromptPosition as i32,
                    indexing: wire::InputIndexing::PackedToken as i32,
                    ..Default::default()
                },
                wire::ValueBinding {
                    buffer: "vision_token_indices".into(),
                    source: wire::ValueSource::ImageFeatureIndex as i32,
                    indexing: wire::InputIndexing::PackedToken as i32,
                    padding: -1,
                    ..Default::default()
                },
                wire::ValueBinding {
                    buffer: "vision_feature_slot".into(),
                    source: wire::ValueSource::ImageFeatureSlot as i32,
                    indexing: wire::InputIndexing::Scalar as i32,
                    padding: -1,
                    ..Default::default()
                },
            ],
            state_rows_per_request: 1,
            ..Default::default()
        };
        let restored = wire::GraphContract::decode(graph.encode_to_vec().as_slice()).unwrap();
        assert_eq!(restored, graph);
        assert_eq!(restored.inputs[0].source, 10);
        assert_eq!(restored.inputs[1].source, 11);
        assert_eq!(restored.inputs[2].source, 38);
        assert_eq!(wire::ValueSource::DiffusionStepIndex as i32, 44);
        assert_eq!(wire::ValueSource::DiffusionStepCount as i32, 45);
        assert_eq!(wire::ValueSource::ImageWidth as i32, 46);
        assert_eq!(wire::ValueSource::ImageHeight as i32, 47);
        assert_eq!(wire::ValueSource::VideoFrames as i32, 48);
        assert_eq!(wire::ValueSource::LanguageIndex as i32, 49);
        assert_eq!(wire::ValueSource::AudioTensor as i32, 50);
        assert_eq!(wire::ValueSource::AudioFeatureSlot as i32, 51);
        assert_eq!(wire::ValueSource::AudioLength as i32, 52);
        assert_eq!(wire::GraphOperation::AudioEncode as i32, 18);
        assert_eq!(crate::model::contract::ValueSource::DiffusionStepIndex as i32, 44);
        assert_eq!(crate::model::contract::ValueSource::DiffusionStepCount as i32, 45);
        assert_eq!(crate::model::contract::ValueSource::ImageWidth as i32, 46);
        assert_eq!(crate::model::contract::ValueSource::ImageHeight as i32, 47);
        assert_eq!(crate::model::contract::ValueSource::VideoFrames as i32, 48);
        assert_eq!(crate::model::contract::ValueSource::LanguageIndex as i32, 49);
        assert_eq!(crate::model::contract::ValueSource::AudioTensor as i32, 50);
        assert_eq!(crate::model::contract::ValueSource::AudioFeatureSlot as i32, 51);
        assert_eq!(crate::model::contract::ValueSource::AudioLength as i32, 52);
        assert_eq!(crate::model::contract::GraphOperation::AudioEncode as i32, 18);
        assert_eq!(wire::OutputKind::VideoNv12U8 as i32, 9);
        assert_eq!(crate::model::contract::OutputKind::VideoNv12U8 as i32, 9);
        let contract: crate::model::contract::GraphContract =
            serde_json::from_value(serde_json::to_value(restored).unwrap()).unwrap();
        assert_eq!(
            contract.inputs[0].source,
            crate::model::contract::ValueSource::PromptPosition
        );
        assert_eq!(
            contract.inputs[1].source,
            crate::model::contract::ValueSource::ImageFeatureIndex
        );
        assert_eq!(
            contract.inputs[2].source,
            crate::model::contract::ValueSource::ImageFeatureSlot
        );
    }
}
