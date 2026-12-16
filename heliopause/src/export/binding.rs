/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! CPython handoff for retained preparation resources.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use super::{CaptureRequest, recorder::NativeModuleRecorder};
use crate::lifetime::OwnerLease;

#[pyfunction]
#[pyo3(signature=(request, owners, recorder=None))]
fn export_capture(
    py: Python<'_>,
    request: &str,
    owners: Py<PyAny>,
    recorder: Option<PyRef<'_, NativeModuleRecorder>>,
) -> PyResult<NativeRankOutput> {
    if owners.bind(py).is_none() {
        return Err(PyValueError::new_err(
            "export owners must retain graph templates and allocation storage",
        ));
    }
    let request: CaptureRequest = serde_json::from_str(request)
        .map_err(|e| PyValueError::new_err(format!("invalid export metadata: {e}")))?;
    py.detach(|| validate_metadata(&request))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut lease = OwnerLease(Some(owners));
    let recorder_lock = recorder.as_ref().map(|r| &r.recorder);
    let outcome = py.detach(|| {
        let result = match recorder_lock {
            Some(recorder) => {
                let recorder = recorder
                    .lock()
                    .map_err(|_| super::invalid("module recorder lock poisoned"))?;
                super::capture::capture_rank(&request, Some(&*recorder))
            }
            None => super::capture::capture_rank(&request, None),
        };
        let result = result.and_then(|mut output| {
            let publication = (|| -> super::Result<()> {
                if request.sources {
                    if request.publisher.is_some() {
                        return Err(super::invalid(
                            "a signed core cannot reference staged sources",
                        ));
                    }
                    super::core::write_sources(&request.path, &output)?;
                } else {
                    let publisher = request
                        .publisher
                        .clone()
                        .map(serde_json::from_value::<super::protection::PublisherRequest>)
                        .transpose()?
                        .map(|p| p.publisher())
                        .transpose()?
                        .ok_or_else(|| super::invalid("export requires a publisher identity"))?;
                    super::core::publish_payload(
                        &request.path,
                        std::slice::from_ref(&output),
                        output.index.peer_memory.clone(),
                        output.index.cluster.clone(),
                        &publisher,
                        request.options.cache.clone(),
                        request.options.no_weights,
                        "directory",
                    )?;
                }
                Ok(())
            })();
            if !request.sources || publication.is_err() {
                if let Some(staging) = output.staging.take() {
                    let _ = std::fs::remove_dir_all(staging);
                }
            }
            publication?;
            Ok(output)
        });
        let drain = super::capture::drain_context(request.context);
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((result, drain))
    });
    let (result, drain) = outcome.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if drain.is_ok() {
        drop(lease.take_after_drain());
    }
    if let Err(error) = drain {
        let primary = result
            .as_ref()
            .err()
            .map(|e| format!("{e}; "))
            .unwrap_or_default();
        return Err(PyRuntimeError::new_err(format!(
            "{primary}export CUDA drain failed; preparation owners retained: {error}"
        )));
    }
    let result = result.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(NativeRankOutput { output: result })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_capture, module)?)?;
    module.add_function(wrap_pyfunction!(export_synchronize, module)?)?;
    module.add_function(wrap_pyfunction!(export_reset_peer_storage, module)?)?;
    module.add_function(wrap_pyfunction!(export_serving, module)?)?;
    module.add_class::<NativeExportStage>()?;
    module.add_class::<NativeRankOutput>()?;
    super::recorder::register(module)?;
    super::core::register(module)?;
    super::conversion::register(module)?;
    super::weight_reuse::register(module)?;
    #[cfg(unix)]
    super::transfer::register(module)?;
    module.add_function(wrap_pyfunction!(export_source_identity, module)?)?;
    module.add_function(wrap_pyfunction!(build_source_identity, module)?)?;
    module.add_function(wrap_pyfunction!(embedded_publishers, module)?)?;
    Ok(())
}

pub(crate) fn message<T: prost::Message + Default>(
    name: &str,
    value: &serde_json::Value,
) -> super::Result<T> {
    let pool =
        prost_reflect::DescriptorPool::decode(helios_core::runtime_core::WIRE_DESCRIPTOR)?;
    let descriptor = pool
        .get_message_by_name(&format!("flare.runtime.{name}"))
        .ok_or_else(|| super::invalid(format!("unknown core message {name}")))?;
    let dynamic = prost_reflect::DynamicMessage::deserialize(descriptor, value.clone())?;
    Ok(dynamic.transcode_to()?)
}

pub(crate) fn execution(
    value: &serde_json::Value,
    allocations: &[super::Allocation],
) -> super::Result<super::wire::Execution> {
    let mut value = value.clone();
    let object = value
        .as_object_mut()
        .ok_or_else(|| super::invalid("execution metadata must be an object"))?;
    object.remove("context");
    object.remove("device");
    let buffers = object
        .get_mut("buffers")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| super::invalid("execution buffers must be an array"))?;
    for buffer in buffers {
        let buffer = buffer
            .as_object_mut()
            .ok_or_else(|| super::invalid("invalid execution buffer"))?;
        if let Some(address) = buffer.remove("address") {
            let address = address
                .as_u64()
                .ok_or_else(|| super::invalid("invalid buffer address"))?;
            let nbytes = buffer
                .get("nbytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| super::invalid("invalid buffer extent"))?;
            let allocation = allocations
                .iter()
                .find(|a| {
                    address >= a.address
                        && address
                            .checked_add(nbytes)
                            .is_some_and(|end| end <= a.address + a.nbytes)
                })
                .ok_or_else(|| super::invalid("execution buffer is outside registered storage"))?;
            buffer.insert("reference".into(),serde_json::json!({"allocation":allocation.name,"offset":address-allocation.address}));
        }
    }
    const RESERVED_OUTPUT_BUFFERS: [&str; 8] = [
        "frame_index",
        "submission_sequence",
        "completion_records",
        "completion_logprobs",
        "prompt_logprobs",
        "proposal_confidence",
        "completion_speculative_survival",
        "readiness_timestamps",
    ];
    let buffers_snapshot = object
        .get("buffers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let graphs = object
        .get_mut("graphs")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| super::invalid("execution graphs must be an array"))?;
    let mut all_output_buffers = std::collections::BTreeSet::new();
    let mut all_input_buffers = std::collections::BTreeSet::new();
    for graph in graphs {
        let graph = graph
            .as_object_mut()
            .ok_or_else(|| super::invalid("invalid execution graph"))?;
        graph.remove("handle");
        if graph
            .get("output_bindings")
            .is_some_and(serde_json::Value::is_null)
        {
            graph.remove("output_bindings");
        }
        let kind = graph
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_owned();
        if let Some(inputs) = graph.get("input_bindings").and_then(|v| v.as_array()) {
            for binding in inputs {
                if let Some(name) = binding.get("buffer_name").and_then(|v| v.as_str()) {
                    all_input_buffers.insert(name.to_owned());
                }
            }
        }
        let mut graph_outputs = std::collections::BTreeSet::new();
        if let Some(outputs) = graph.get("output_bindings") {
            let outputs = outputs
                .as_array()
                .ok_or_else(|| super::invalid("output_bindings must be an array"))?;
            let batch_capacity = graph
                .get("batch_capacity")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            for binding in outputs {
                let binding = binding
                    .as_object()
                    .ok_or_else(|| super::invalid("output_binding must be an object"))?;
                let buffer_name = binding
                    .get("buffer_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        super::invalid("output_binding requires a nonempty buffer_name")
                    })?;
                if let Some(flag) = binding.get("rank_zero_only")
                    && !flag.is_boolean()
                {
                    return Err(super::invalid(
                        "output_binding rank_zero_only must be a boolean",
                    ));
                }
                if !graph_outputs.insert(buffer_name.to_owned()) {
                    return Err(super::invalid(format!(
                        "duplicate output_binding {buffer_name:?}"
                    )));
                }
                if RESERVED_OUTPUT_BUFFERS.contains(&buffer_name) {
                    return Err(super::invalid(format!(
                        "output_binding cannot alias reserved buffer {buffer_name:?}"
                    )));
                }
                if batch_capacity == 0 {
                    return Err(super::invalid(
                        "output_binding requires positive graph batch_capacity",
                    ));
                }
                let out_buf = buffers_snapshot
                    .iter()
                    .find(|b| b.get("name").and_then(|v| v.as_str()) == Some(buffer_name))
                    .ok_or_else(|| {
                        super::invalid(format!(
                            "output_binding {buffer_name:?} is not a registered buffer"
                        ))
                    })?;
                let leading = out_buf
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .and_then(|shape| shape.first())
                    .and_then(|v| v.as_u64());
                let nbytes = out_buf.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0);
                if leading != Some(batch_capacity)
                    || nbytes == 0
                    || nbytes % batch_capacity != 0
                {
                    return Err(super::invalid(format!(
                        "output_binding {buffer_name:?} must have shape[0] == {batch_capacity} and positive nbytes divisible by {batch_capacity}"
                    )));
                }
                all_output_buffers.insert(buffer_name.to_owned());
            }
        }
        if kind == "diffusion_decode" && graph_outputs.is_empty() {
            return Err(super::invalid(
                "diffusion_decode graph requires at least one output_binding",
            ));
        }
        let width = graph
            .get("token_capacity")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let speculative = graph
            .get("speculation_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if kind == "speculative" || kind == "mixed" && speculative {
            if !graph.contains_key("draft_tokens") {
                return Err(super::invalid("speculative graph lacks explicit proposal depth"));
            }
            graph.insert("verify_tokens".into(), width.into());
            graph.insert("draft_source".into(), "MTP".into());
        }
    }
    if all_output_buffers
        .iter()
        .any(|name| all_input_buffers.contains(name))
    {
        return Err(super::invalid(
            "output_bindings cannot overlap graph input_bindings",
        ));
    }
    if let Some(tuners) = object.get_mut("tuning_graphs") {
        for tuner in tuners.as_array_mut()
            .ok_or_else(|| super::invalid("tuning graphs must be an array"))? {
            tuner.as_object_mut()
                .ok_or_else(|| super::invalid("invalid tuning graph"))?.remove("handle");
        }
    }
    if let Some(workers) = object.get("persistent_workers").cloned() {
        if workers.is_null() {
            object.remove("persistent_workers");
        } else {
            let workers = workers
                .as_array()
                .ok_or_else(|| super::invalid("persistent_workers must be an array"))?;
            if workers.len() > 1 {
                return Err(super::invalid(
                    "at most one persistent worker is supported per rank",
                ));
            }
            let buffers = object
                .get("buffers")
                .and_then(|v| v.as_array())
                .ok_or_else(|| super::invalid("execution buffers must be an array"))?;
            let serving_names: Vec<&str> = object
                .get("graphs")
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .filter_map(|g| g.get("name").and_then(|n| n.as_str()))
                .collect();
            let tuning_names: Vec<&str> = object
                .get("tuning_graphs")
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .filter_map(|g| g.get("name").and_then(|n| n.as_str()))
                .collect();
            let resolve_mapped_host =
                |buf_name: &str, offset: u64, nbytes: u64| -> super::Result<(String, u64)> {
                    if let Some(buf) = buffers
                        .iter()
                        .find(|b| b.get("name").and_then(|n| n.as_str()) == Some(buf_name))
                    {
                        let buf_nbytes = buf.get("nbytes").and_then(|v| v.as_u64()).ok_or_else(
                            || super::invalid("persistent worker buffer lacks nbytes"),
                        )?;
                        let end = offset.checked_add(nbytes).ok_or_else(|| {
                            super::invalid("persistent worker buffer offset overflow")
                        })?;
                        if end > buf_nbytes {
                            return Err(super::invalid(
                                "persistent worker range exceeds registered buffer",
                            ));
                        }
                        let reference = buf
                            .get("reference")
                            .and_then(|v| v.as_object())
                            .ok_or_else(|| {
                                super::invalid(
                                    "persistent worker buffer lacks allocation reference",
                                )
                            })?;
                        let alloc_name = reference
                            .get("allocation")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                super::invalid("persistent worker reference lacks allocation name")
                            })?;
                        let alloc_offset = reference
                            .get("offset")
                            .and_then(|v| v.as_u64())
                            .ok_or_else(|| {
                                super::invalid("persistent worker reference lacks offset")
                            })?;
                        let alloc = allocations
                            .iter()
                            .find(|a| a.name == alloc_name)
                            .ok_or_else(|| {
                                super::invalid("persistent worker allocation not found")
                            })?;
                        if alloc.memory != "mapped_host" || alloc.sizing.is_some() {
                            return Err(super::invalid(
                                "persistent worker stop flag must reside in a fixed mapped_host allocation",
                            ));
                        }
                        let final_offset = alloc_offset.checked_add(offset).ok_or_else(|| {
                            super::invalid("persistent worker allocation offset overflow")
                        })?;
                        let final_end = final_offset.checked_add(nbytes).ok_or_else(|| {
                            super::invalid("persistent worker allocation offset overflow")
                        })?;
                        if final_end > alloc.nbytes {
                            return Err(super::invalid(
                                "persistent worker range exceeds mapped_host allocation",
                            ));
                        }
                        return Ok((alloc_name.to_owned(), final_offset));
                    }
                    if let Some(alloc) = allocations.iter().find(|a| a.name == buf_name) {
                        if alloc.memory != "mapped_host" || alloc.sizing.is_some() {
                            return Err(super::invalid(
                                "persistent worker stop flag must reside in a fixed mapped_host allocation",
                            ));
                        }
                        let end = offset.checked_add(nbytes).ok_or_else(|| {
                            super::invalid("persistent worker allocation offset overflow")
                        })?;
                        if end > alloc.nbytes {
                            return Err(super::invalid(
                                "persistent worker range exceeds mapped_host allocation",
                            ));
                        }
                        return Ok((buf_name.to_owned(), offset));
                    }
                    Err(super::invalid(
                        "persistent worker references unknown stop_flag buffer or allocation",
                    ))
                };
            let mut resolved = Vec::with_capacity(workers.len());
            for worker in workers {
                let mut worker_obj = worker
                    .as_object()
                    .ok_or_else(|| super::invalid("persistent worker entry must be an object"))?
                    .clone();
                worker_obj.remove("handle");
                let sm_count = worker_obj
                    .get("worker_sm_count")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| {
                        super::invalid(
                            "persistent worker requires a positive uint32 worker_sm_count",
                        )
                    })?;
                if sm_count == 0 || sm_count > u32::MAX as u64 {
                    return Err(super::invalid(
                        "persistent worker requires a positive uint32 worker_sm_count",
                    ));
                }
                let graph = worker_obj
                    .get("graph")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        super::invalid("persistent worker requires a nonempty graph name")
                    })?;
                if serving_names.contains(&graph) || tuning_names.contains(&graph) {
                    return Err(super::invalid(
                        "persistent worker graph must be distinct from serving and tuning graphs",
                    ));
                }
                let resolve_host_ref = |field: &str,
                                        align_label: &str,
                                        ref_obj: &serde_json::Map<String, serde_json::Value>,
                                        nbytes: u64,
                                        alignment: u64|
                 -> super::Result<serde_json::Value> {
                    let alloc_name = ref_obj
                        .get("allocation")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            super::invalid(format!(
                                "persistent worker {field} requires an allocation name"
                            ))
                        })?;
                    let offset = match ref_obj.get("offset") {
                        None => 0,
                        Some(v) => v.as_u64().ok_or_else(|| {
                            super::invalid(format!(
                                "persistent worker {field} offset must be a nonnegative integer"
                            ))
                        })?,
                    };
                    let (resolved_alloc, resolved_off) =
                        resolve_mapped_host(alloc_name, offset, nbytes)?;
                    if resolved_off % alignment != 0 {
                        return Err(super::invalid(format!(
                            "persistent worker {align_label} offset must be {alignment}-byte aligned"
                        )));
                    }
                    Ok(serde_json::json!({
                        "allocation": resolved_alloc,
                        "offset": resolved_off
                    }))
                };
                let stop_flag = worker_obj
                    .get("stop_flag")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        super::invalid("persistent worker requires a stop_flag reference")
                    })?;
                let resolved_stop = resolve_host_ref("stop_flag", "stop flag", stop_flag, 4, 4)?;
                worker_obj.insert("stop_flag".into(), resolved_stop);
                let metrics_val = worker_obj.get("metrics").filter(|v| !v.is_null()).cloned();
                let metrics_count = match worker_obj.get("metrics_count").filter(|v| !v.is_null()) {
                    None => 0u64,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        super::invalid(
                            "persistent worker metrics_count must be a nonnegative uint32",
                        )
                    })?,
                };
                if metrics_count > u32::MAX as u64 {
                    return Err(super::invalid(
                        "persistent worker metrics_count must fit in uint32",
                    ));
                }
                match (metrics_val, metrics_count) {
                    (None, 0) => {
                        worker_obj.remove("metrics");
                    }
                    (Some(_), 0) => {
                        return Err(super::invalid(
                            "persistent worker metrics reference requires a positive metrics_count",
                        ));
                    }
                    (None, _) => {
                        return Err(super::invalid(
                            "persistent worker metrics_count requires a metrics reference",
                        ));
                    }
                    (Some(metrics_val), count) => {
                        let metrics_obj = metrics_val.as_object().ok_or_else(|| {
                            super::invalid("persistent worker metrics must be an object")
                        })?;
                        let metrics_bytes = count.checked_mul(8).ok_or_else(|| {
                            super::invalid("persistent worker metrics size overflow")
                        })?;
                        let resolved_metrics =
                            resolve_host_ref("metrics", "metrics", metrics_obj, metrics_bytes, 8)?;
                        worker_obj.insert("metrics".into(), resolved_metrics);
                    }
                }
                resolved.push(serde_json::Value::Object(worker_obj));
            }
            object.insert(
                "persistent_workers".into(),
                serde_json::Value::Array(resolved),
            );
        }
    }
    if let Some(channels) = object.get("async_transfers").cloned() {
        if channels.is_null() {
            object.remove("async_transfers");
        } else {
            let channels = channels
                .as_array()
                .ok_or_else(|| super::invalid("async_transfers must be an array"))?;
            let buffers = object
                .get("buffers")
                .and_then(|v| v.as_array())
                .ok_or_else(|| super::invalid("execution buffers must be an array"))?;
            let resolve_ref = |expected_memory: &str,
                               label: &str,
                               ref_obj: &serde_json::Map<String, serde_json::Value>,
                               nbytes: u64,
                               alignment: u64|
             -> super::Result<serde_json::Value> {
                let target_name = ref_obj
                    .get("allocation")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        super::invalid(format!("async transfer {label} requires an allocation name"))
                    })?;
                let offset = match ref_obj.get("offset") {
                    None => 0,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        super::invalid(format!(
                            "async transfer {label} offset must be a nonnegative integer"
                        ))
                    })?,
                };
                let (resolved_alloc, resolved_off) = if let Some(buf) = buffers
                    .iter()
                    .find(|b| b.get("name").and_then(|n| n.as_str()) == Some(target_name))
                {
                    let buf_nbytes = buf.get("nbytes").and_then(|v| v.as_u64()).ok_or_else(|| {
                        super::invalid(format!("async transfer {label} buffer lacks nbytes"))
                    })?;
                    let end = offset.checked_add(nbytes).ok_or_else(|| {
                        super::invalid(format!("async transfer {label} offset overflow"))
                    })?;
                    if end > buf_nbytes {
                        return Err(super::invalid(format!(
                            "async transfer {label} range exceeds registered buffer"
                        )));
                    }
                    let reference = buf
                        .get("reference")
                        .and_then(|v| v.as_object())
                        .ok_or_else(|| {
                            super::invalid(format!(
                                "async transfer {label} buffer lacks allocation reference"
                            ))
                        })?;
                    let alloc_name = reference
                        .get("allocation")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            super::invalid(format!(
                                "async transfer {label} reference lacks allocation name"
                            ))
                        })?;
                    let alloc_offset = reference
                        .get("offset")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| {
                            super::invalid(format!(
                                "async transfer {label} reference lacks offset"
                            ))
                        })?;
                    let alloc = allocations
                        .iter()
                        .find(|a| a.name == alloc_name)
                        .ok_or_else(|| {
                            super::invalid(format!("async transfer {label} allocation not found"))
                        })?;
                    if alloc.memory != expected_memory || alloc.sizing.is_some() {
                        return Err(super::invalid(format!(
                            "async transfer {label} must reside in a fixed {expected_memory} allocation"
                        )));
                    }
                    let final_offset = alloc_offset.checked_add(offset).ok_or_else(|| {
                        super::invalid(format!("async transfer {label} offset overflow"))
                    })?;
                    let final_end = final_offset.checked_add(nbytes).ok_or_else(|| {
                        super::invalid(format!("async transfer {label} offset overflow"))
                    })?;
                    if final_end > alloc.nbytes {
                        return Err(super::invalid(format!(
                            "async transfer {label} range exceeds allocation"
                        )));
                    }
                    (alloc_name.to_owned(), final_offset)
                } else if let Some(alloc) = allocations.iter().find(|a| a.name == target_name) {
                    if alloc.memory != expected_memory || alloc.sizing.is_some() {
                        return Err(super::invalid(format!(
                            "async transfer {label} must reside in a fixed {expected_memory} allocation"
                        )));
                    }
                    let end = offset.checked_add(nbytes).ok_or_else(|| {
                        super::invalid(format!("async transfer {label} offset overflow"))
                    })?;
                    if end > alloc.nbytes {
                        return Err(super::invalid(format!(
                            "async transfer {label} range exceeds allocation"
                        )));
                    }
                    (target_name.to_owned(), offset)
                } else {
                    return Err(super::invalid(format!(
                        "async transfer references unknown {label} buffer or allocation"
                    )));
                };
                if resolved_off % alignment != 0 {
                    return Err(super::invalid(format!(
                        "async transfer {label} offset must be {alignment}-byte aligned"
                    )));
                }
                Ok(serde_json::json!({
                    "allocation": resolved_alloc,
                    "offset": resolved_off,
                }))
            };
            let mut seen_names = std::collections::BTreeSet::new();
            let mut resolved = Vec::with_capacity(channels.len());
            for channel in channels {
                let mut ch_obj = channel
                    .as_object()
                    .ok_or_else(|| super::invalid("async transfer entry must be an object"))?
                    .clone();
                let name = ch_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| super::invalid("async transfer channel requires a nonempty name"))?
                    .to_owned();
                if !seen_names.insert(name) {
                    return Err(super::invalid("duplicate async transfer channel name"));
                }
                let pool_name = ch_obj
                    .get("device_pool")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| super::invalid("async transfer channel requires device_pool"))?;
                let pool_alloc = allocations
                    .iter()
                    .find(|a| a.name == pool_name)
                    .ok_or_else(|| {
                        super::invalid("async transfer device_pool allocation not found")
                    })?;
                let is_device_pool = pool_alloc.memory == "device"
                    && pool_alloc.sizing.as_ref().is_some_and(|s| {
                        s.get("capacity").is_some_and(|c| {
                            c.as_str() == Some("DEVICE_POOL") || c.as_u64() == Some(2)
                        })
                    });
                if !is_device_pool {
                    return Err(super::invalid(
                        "async transfer device_pool must reference a Capacity::DEVICE_POOL allocation",
                    ));
                }
                let ring_capacity = ch_obj
                    .get("ring_capacity")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| super::invalid("async transfer ring_capacity is required"))?;
                if ring_capacity < u64::from(helios_core::async_transfer::MIN_RING_CAPACITY)
                    || ring_capacity > u64::from(helios_core::async_transfer::MAX_RING_CAPACITY)
                    || !ring_capacity.is_power_of_two()
                {
                    return Err(super::invalid(
                        "async transfer ring_capacity must be a power of two in [16, 4096]",
                    ));
                }
                let completion_slots = ch_obj
                    .get("completion_slots")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| super::invalid("async transfer completion_slots is required"))?;
                if completion_slots == 0 || completion_slots > u32::MAX as u64 {
                    return Err(super::invalid(
                        "async transfer completion_slots must be a positive uint32",
                    ));
                }
                let alignment = ch_obj
                    .get("alignment")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| super::invalid("async transfer alignment is required"))?;
                if alignment < 4096 || alignment > u32::MAX as u64 || !alignment.is_power_of_two() {
                    return Err(super::invalid(
                        "async transfer alignment must be a power of two >= 4096",
                    ));
                }
                let min_control = helios_core::async_transfer::required_control_bytes(
                    ring_capacity as u32,
                    completion_slots as u32,
                )
                .ok_or_else(|| super::invalid("async transfer control size overflow"))?;
                let control_bytes = ch_obj
                    .get("control_bytes")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| super::invalid("async transfer control_bytes is required"))?;
                if control_bytes < min_control {
                    return Err(super::invalid(
                        "async transfer control_bytes is smaller than header, ring, and completion slots",
                    ));
                }
                let control_obj = ch_obj
                    .get("control")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| super::invalid("async transfer requires a control reference"))?;
                let resolved_ctrl =
                    resolve_ref("mapped_host", "control", control_obj, control_bytes, 64)?;
                ch_obj.insert("control".into(), resolved_ctrl);
                if let Some(comp_val) = ch_obj.get("device_completions").filter(|v| !v.is_null()).cloned() {
                    let comp_obj = comp_val.as_object().ok_or_else(|| {
                        super::invalid("async transfer device_completions must be an object")
                    })?;
                    let comp_bytes = completion_slots.checked_mul(8).ok_or_else(|| {
                        super::invalid("async transfer device_completions size overflow")
                    })?;
                    let resolved_comp =
                        resolve_ref("device", "device_completions", comp_obj, comp_bytes, 8)?;
                    ch_obj.insert("device_completions".into(), resolved_comp);
                } else {
                    ch_obj.remove("device_completions");
                }
                resolved.push(serde_json::Value::Object(ch_obj));
            }
            object.insert(
                "async_transfers".into(),
                serde_json::Value::Array(resolved),
            );
        }
    }
    if object
        .get("grammar_delivery")
        .is_some_and(serde_json::Value::is_null)
    {
        object.remove("grammar_delivery");
    }
    if let Some(gd_val) = object.get("grammar_delivery").cloned() {
        let gd = gd_val
            .as_object()
            .ok_or_else(|| super::invalid("grammar_delivery must be an object"))?;
        let buffers = object
            .get("buffers")
            .and_then(|v| v.as_array())
            .ok_or_else(|| super::invalid("execution buffers must be an array"))?;
        let req_cap = object
            .get("max_active")
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| n.checked_next_power_of_two())
            .ok_or_else(|| super::invalid("invalid max_active for grammar_delivery"))?;
        let completion_cap = helios_core::execution::resolve_completion_token_capacity(
            object
                .get("completion_token_capacity")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32,
        );
        let get_str = |key: &str| -> super::Result<&str> {
            gd.get(key)
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| super::invalid(format!("grammar_delivery.{key} must be nonempty")))
        };
        let mailbox_name = get_str("mailbox_buffer")?;
        let rmi_name = get_str("row_mask_index_buffer")?;
        let masks_name = get_str("masks_buffer")?;
        let ready_event = get_str("ready_event")?;
        let max_packed_rows = gd
            .get("max_packed_rows")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| super::invalid("grammar_delivery.max_packed_rows is required"))?
            as usize;
        let mask_words = gd
            .get("mask_words")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| super::invalid("grammar_delivery.mask_words is required"))?
            as usize;
        let commit_cap = gd
            .get("commit_token_capacity")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                super::invalid("grammar_delivery.commit_token_capacity is required")
            })? as usize;
        let readiness_interval = gd
            .get("readiness_interval")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let desc = helios_core::grammar_delivery::Descriptor {
            mailbox_buffer: mailbox_name.into(),
            row_mask_index_buffer: rmi_name.into(),
            masks_buffer: masks_name.into(),
            ready_event: ready_event.into(),
            max_packed_rows,
            mask_words,
            commit_token_capacity: commit_cap,
            readiness_interval,
        };
        desc.validate(req_cap, completion_cap)
            .map_err(|e| super::invalid(e.to_string()))?;
        let mailbox_buf = buffers
            .iter()
            .find(|b| b.get("name").and_then(|n| n.as_str()) == Some(mailbox_name))
            .ok_or_else(|| super::invalid("grammar_delivery.mailbox_buffer is not registered"))?;
        let mb_alloc_name = mailbox_buf
            .get("reference")
            .and_then(|r| r.get("allocation"))
            .and_then(|a| a.as_str())
            .ok_or_else(|| {
                super::invalid("grammar_delivery.mailbox_buffer lacks allocation reference")
            })?;
        let mb_alloc = allocations
            .iter()
            .find(|a| a.name == mb_alloc_name)
            .ok_or_else(|| {
                super::invalid("grammar_delivery.mailbox_buffer references unknown allocation")
            })?;
        if mb_alloc.memory != "mapped_host" {
            return Err(super::invalid(
                "grammar_delivery.mailbox_buffer must reside in mapped_host memory",
            ));
        }
        let mb_required =
            helios_core::grammar_delivery::mailbox_bytes(req_cap, commit_cap).unwrap() as u64;
        let mb_nbytes = mailbox_buf.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0);
        if mailbox_buf.get("dtype").and_then(|v| v.as_str()) != Some("int64")
            || mb_nbytes < mb_required
        {
            return Err(super::invalid(
                "grammar_delivery.mailbox_buffer must be int64 covering request capacity",
            ));
        }
        for (name, expected_shape) in [
            (rmi_name, vec![max_packed_rows as u64]),
            (masks_name, vec![max_packed_rows as u64, mask_words as u64]),
        ] {
            let buf = buffers
                .iter()
                .find(|b| b.get("name").and_then(|n| n.as_str()) == Some(name))
                .ok_or_else(|| {
                    super::invalid(format!("grammar_delivery buffer {name:?} is not registered"))
                })?;
            let shape: Vec<u64> = buf
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect())
                .unwrap_or_default();
            if buf.get("dtype").and_then(|v| v.as_str()) != Some("int32") || shape != expected_shape
            {
                return Err(super::invalid(format!(
                    "grammar_delivery buffer {name:?} must be int32{expected_shape:?}"
                )));
            }
        }
    } else if object
        .get("graphs")
        .and_then(|v| v.as_array())
        .is_some_and(|graphs| {
            graphs.iter().any(|g| {
                g.get("grammar_delivery")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            })
        })
    {
        return Err(super::invalid(
            "graph declares grammar_delivery without Execution.grammar_delivery",
        ));
    }
    message("Execution", &value)
}

pub(crate) fn finish_rank(
    request: &CaptureRequest,
    output: &mut super::RankOutput,
) -> super::Result<()> {
    use super::{FilePart, FileSource, wire};
    let mut cursor = output
        .payload
        .iter()
        .map(|p| p.offset + p.source.nbytes)
        .max()
        .unwrap_or(0);
    if let Some(server) = request.server.as_ref() {
        let assets = serving_metadata(&mut output.index, server)?;
        let progress = if request.rank == 0 {
            helios_core::startup::StartupProgress::stderr_rows()
        } else {
            helios_core::startup::StartupProgress::silent()
        };
        let phase = progress.phase("Export frontend assets", None);
        for (name, asset) in assets {
            let stage = output
                .staging
                .as_ref()
                .ok_or_else(|| super::invalid("asset export requires rank staging storage"))?;
            let (path, nbytes, digest) = write_asset(stage, &name, &asset, request.world_size)?;
            phase.advance_bytes(nbytes);
            cursor = align(cursor)?;
            output.index.assets.push(wire::Asset {
                name: name.clone(),
                sha256: digest.into(),
                payload: Some(wire::Span {
                    offset: cursor,
                    nbytes,
                    ..Default::default()
                }),
            });
            output.payload.push(FilePart {
                offset: cursor,
                source: FileSource {
                    path,
                    offset: 0,
                    nbytes,
                },
            });
            cursor = cursor
                .checked_add(nbytes)
                .ok_or_else(|| super::invalid("payload extent overflow"))?;
        }
        phase.finish("");
    }
    if let Some(data) = request.core_data.as_ref() {
        if let Some(source) = request.options.reuse_weights.as_ref() {
            let engram = source.engram(request, output, data)?;
            output.weight_payload.get_or_insert_with(Default::default).engram = Some(engram);
        } else {
            let mut data = data.clone();
            if let Some(tables) = data.get_mut("tables").and_then(|v| v.as_array_mut()) {
                for table in tables {
                    append_planes(table, &mut cursor, &mut output.payload)?;
                    if let Some(shards) = table.get_mut("shards").and_then(|v| v.as_array_mut()) {
                        for shard in shards {
                            append_planes(shard, &mut cursor, &mut output.payload)?;
                        }
                    }
                }
            }
            output.index.engram = Some(message("Engram", &data)?);
        }
    }
    if let Some(weights) = request.rebuild_weights.as_ref() {
        let mut weights = weights.clone();
        let mut unavailable = weights
            .get_mut("unavailable")
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| super::invalid("invalid unavailable weight list"))?
            .clone();
        let tensors = weights
            .get_mut("tensors")
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| super::invalid("invalid weight view list"))?;
        let mut retained = Vec::new();
        for tensor in tensors.drain(..) {
            let mut tensor = tensor
                .as_object()
                .ok_or_else(|| super::invalid("invalid weight view"))?
                .clone();
            let address = tensor
                .remove("address")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| super::invalid("weight address is required"))?;
            let extent = tensor
                .remove("extent")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| super::invalid("weight extent is required"))?;
            let end = address
                .checked_add(extent)
                .ok_or_else(|| super::invalid("weight extent overflow"))?;
            let allocation = output.allocations.iter().find(|a| {
                a.memory != "peer"
                    && a.sizing.is_none()
                    && a.address <= address
                    && end <= a.address + a.nbytes
            });
            if let Some(allocation) = allocation.filter(|_| {
                !request
                    .zero_ranges
                    .iter()
                    .any(|&(start, n)| address < start + n && start < end)
            }) {
                tensor.insert("storage".into(),serde_json::json!({"allocation":allocation.name,"offset":address-allocation.address}));
                retained.push(tensor.into());
            } else {
                unavailable.push(
                    tensor
                        .get("name")
                        .cloned()
                        .ok_or_else(|| super::invalid("weight name is required"))?,
                );
            }
        }
        *tensors = retained;
        weights["unavailable"] = unavailable.into();
        let weights = message("RebuildWeights", &weights)?;
        validate_rebuild_weights(&weights, &output.index.ranks[0].allocations)?;
        output.index.ranks[0].rebuild_weights = Some(weights);
    }
    for transport in &request.transports {
        if output.index.ranks[0].roce.is_some() {
            return Err(super::invalid("a rank exports at most one RoCE transport"));
        }
        let transport = serde_json::json!({
            "proxy_abi":transport["proxy_abi"],"world":transport["world_size"],"rank":transport["rank"],
            "region_address":transport["region"]["address"],"region_bytes":transport["region"]["nbytes"],
            "counters_address":transport["counters"]["address"],"counters_bytes":transport["counters"]["nbytes"],
            "slot_bytes":transport["slot_bytes"],"pipe_bytes":transport["pipe_bytes"],
            "ctrl_offset":transport["ctrl_offset"],"varlen_bytes":transport.get("varlen_bytes").cloned().unwrap_or(0.into())
        });
        output.index.ranks[0].roce = Some(message("RoceTransport", &transport)?);
    }
    Ok(())
}

fn validate_rebuild_weights(
    catalog: &super::wire::RebuildWeights,
    allocations: &[super::wire::Allocation],
) -> super::Result<()> {
    use std::collections::{HashMap, HashSet};
    if catalog.version != 1 {
        return Err(super::invalid(format!(
            "unsupported prepared-weight catalog version {}", catalog.version
        )));
    }
    let allocations: HashMap<_, _> = allocations.iter().map(|a| (a.name.as_str(), a)).collect();
    let mut names = HashSet::new();
    for tensor in &catalog.tensors {
        let width = match tensor.dtype.as_str() {
            "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2"
            | "float8_e4m3fnuz" | "float8_e5m2fnuz" | "float8_e8m0fnu" => Some(1),
            "int16" | "uint16" | "float16" | "bfloat16" => Some(2),
            "int32" | "uint32" | "float32" | "complex32" => Some(4),
            "int64" | "uint64" | "float64" | "complex64" => Some(8),
            "complex128" => Some(16),
            _ => None,
        };
        if tensor.name.is_empty() || !names.insert(tensor.name.as_str())
            || tensor.storage.is_none() || width != Some(tensor.element_bytes)
            || tensor.shape.len() != tensor.stride.len() || tensor.shape.contains(&0)
        {
            return Err(super::invalid("invalid prepared-weight tensor description"));
        }
        let extent = tensor.shape.iter().zip(&tensor.stride).try_fold(1u64, |extent, (&size, &stride)| {
            (size - 1).checked_mul(stride).and_then(|span| extent.checked_add(span))
        }).and_then(|extent| extent.checked_mul(u64::from(tensor.element_bytes)));
        let storage = tensor.storage.as_ref().unwrap();
        let allocation = allocations.get(storage.allocation.as_str());
        let valid = allocation.is_some_and(|a| a.sizing.is_none()
            && a.memory != super::wire::Memory::Peer as i32
            && extent.and_then(|n| storage.offset.checked_add(n)).is_some_and(|end| end <= a.nbytes));
        if !valid {
            return Err(super::invalid(format!(
                "prepared-weight tensor {:?} exceeds fixed stored allocation", tensor.name
            )));
        }
    }
    for name in &catalog.unavailable {
        if name.is_empty() || !names.insert(name.as_str()) {
            return Err(super::invalid("duplicate or empty unavailable prepared-weight name"));
        }
    }
    Ok(())
}

fn align(value: u64) -> super::Result<u64> {
    value
        .checked_add(4095)
        .map(|v| v & !4095)
        .ok_or_else(|| super::invalid("payload extent overflow"))
}

fn append_planes(
    value: &mut serde_json::Value,
    cursor: &mut u64,
    payload: &mut Vec<super::FilePart>,
) -> super::Result<()> {
    for name in ["weights", "scales"] {
        if let Some(parts) = value.get_mut(name) {
            if parts.is_null() {
                continue;
            }
            let sources: Vec<super::FileSource> = serde_json::from_value(parts.clone())?;
            *cursor = align(*cursor)?;
            let start = *cursor;
            for source in sources {
                if source.nbytes == 0
                    || source.offset.checked_add(source.nbytes).is_none_or(|end| {
                        std::fs::metadata(&source.path)
                            .map(|s| end > s.len())
                            .unwrap_or(true)
                    })
                {
                    return Err(super::invalid(
                        "embedding plane source exceeds checkpoint file",
                    ));
                }
                payload.push(super::FilePart {
                    offset: *cursor,
                    source: source.clone(),
                });
                *cursor = cursor
                    .checked_add(source.nbytes)
                    .ok_or_else(|| super::invalid("embedding plane extent overflow"))?;
            }
            *parts = serde_json::json!({"offset":start,"nbytes":*cursor-start});
        }
    }
    Ok(())
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativeExportStage {
    directory: std::sync::Mutex<Option<tempfile::TempDir>>,
    cache: Option<std::path::PathBuf>,
    leases: std::sync::Mutex<
        std::collections::BTreeMap<helios_core::core::PayloadId, crate::core::cache::PayloadObject>,
    >,
    #[pyo3(get)]
    path: String,
}

impl NativeExportStage {
    /// Retain payload object leases for the export's lifetime.
    ///
    /// A closed stage rejects retention instead of accepting leases it will drop
    /// with its workspace, so the caller learns immediately. Duplicate payload
    /// identities across ranks share a single open lease to avoid exhausting
    /// file descriptors.
    pub(crate) fn retain_payload_leases(
        &self,
        leases: crate::export::PayloadLeases,
    ) -> super::Result<()> {
        let directory = self
            .directory
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if directory.is_none() {
            return Err(super::invalid("export stage is closed"));
        }
        // Hold the lifecycle lock while extending the leases, in the same order
        // `close` takes them (directory, then leases), so a concurrent close cannot
        // clear the leases between the check and the extension.
        let mut held = self
            .leases
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for object in leases.0 {
            held.entry(object.id()).or_insert(object);
        }
        drop(directory);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn for_test(cache: Option<std::path::PathBuf>, closed: bool) -> Self {
        Self {
            directory: std::sync::Mutex::new(if closed {
                None
            } else {
                Some(tempfile::tempdir().unwrap())
            }),
            cache,
            leases: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            path: String::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn retained_for_test(&self) -> usize {
        self.leases.lock().unwrap().len()
    }
}

#[pymethods]
impl NativeExportStage {
    #[new]
    #[pyo3(signature=(destination=None, staging=None, cache=None))]
    fn new(
        py: Python<'_>,
        destination: Option<std::path::PathBuf>,
        staging: Option<std::path::PathBuf>,
        cache: Option<std::path::PathBuf>,
    ) -> PyResult<Self> {
        let directory = py
            .detach(|| -> super::Result<_> {
                let workspace = staging_parent(destination.as_deref(), staging.as_deref(), cache.as_deref());
                std::fs::create_dir_all(&workspace)?;
                Ok(tempfile::Builder::new()
                    .prefix(".flare-export-")
                    .tempdir_in(workspace)?)
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            path: directory.path().to_string_lossy().into_owned(),
            directory: std::sync::Mutex::new(Some(directory)),
            cache: cache.map(|path| path.to_path_buf()),
            leases: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        })
    }
    /// Reserve one rank's staged source path inside the live workspace.
    fn rank_path(&self, py: Python<'_>, rank: usize) -> PyResult<String> {
        let root = {
            let directory = self
                .directory
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            directory
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("export stage is closed"))?
                .path()
                .to_path_buf()
        };
        if !py
            .detach(|| root.try_exists())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        {
            return Err(PyRuntimeError::new_err("export stage is closed"));
        }
        Ok(root
            .join(format!("rank-{rank}.json"))
            .to_string_lossy()
            .into_owned())
    }
    /// Lease every cache payload named by staged rank sources, returning the
    /// number of newly acquired leases not already held by this stage.
    ///
    /// Python drops preparation leases when it closes the prepared model, so the
    /// stage keeps its own deduplicated leases until it is closed.
    fn retain_sources(&self, py: Python<'_>, paths: Vec<std::path::PathBuf>) -> PyResult<usize> {
        let cache = self
            .cache
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("export stage has no core cache"))?;
        let already_held: std::collections::BTreeSet<helios_core::core::PayloadId> = self
            .leases
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .keys()
            .copied()
            .collect();
        let retained = py
            .detach(|| -> super::Result<Vec<crate::core::cache::PayloadObject>> {
                let root = crate::core::cache::Root::open(&cache)?;
                let mut seen = already_held;
                let mut objects = Vec::new();
                for path in paths {
                    for id in super::core::source_payload_ids(&path)? {
                        if !seen.insert(id) {
                            continue;
                        }
                        let object = root
                            .payload(id)?
                            .ok_or_else(|| super::invalid(format!("staged source names missing payload {id}")))?;
                        objects.push(object);
                    }
                }
                Ok(objects)
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let count = retained.len();
        // Route through the checked lifecycle path so a concurrent close cannot
        // accept leases after the stage has closed.
        self.retain_payload_leases(crate::export::PayloadLeases(retained))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(count)
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let directory = self
            .directory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.leases
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
        if let Some(directory) = directory {
            py.detach(|| directory.close())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        }
        Ok(())
    }
}

/// Directory that hosts the native export workspace.
///
/// An absent destination means a cache-only export: the workspace comes from
/// explicit staging or the core cache. A relative destination with no
/// directory component resolves to the current directory, never to an empty
/// path.
pub(crate) fn staging_parent(
    destination: Option<&std::path::Path>,
    staging: Option<&std::path::Path>,
    cache: Option<&std::path::Path>,
) -> std::path::PathBuf {
    if let Some(staging) = staging.filter(|path| !path.as_os_str().is_empty()) {
        return staging.to_path_buf();
    }
    if let Some(destination) = destination.filter(|path| !path.as_os_str().is_empty()) {
        return destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."))
            .to_path_buf();
    }
    cache
        .unwrap_or(std::path::Path::new("."))
        .to_path_buf()
}

#[cfg(test)]
mod stage_tests {
    use super::staging_parent;
    use std::path::Path;

    #[test]
    fn staging_parent_normalizes_relative_and_absent_destinations() {
        assert_eq!(
            staging_parent(Some(Path::new("out/core")), Some(Path::new("stage")), Some(Path::new("cache"))),
            Path::new("stage")
        );
        assert_eq!(staging_parent(Some(Path::new("core")), None, None), Path::new("."));
        assert_eq!(
            staging_parent(Some(Path::new("out/core")), None, None),
            Path::new("out")
        );
        assert_eq!(
            staging_parent(None, Some(Path::new("stage")), Some(Path::new("cache"))),
            Path::new("stage")
        );
        assert_eq!(
            staging_parent(None, None, Some(Path::new("cache"))),
            Path::new("cache")
        );
        assert_eq!(staging_parent(None, None, None), Path::new("."));
    }
}

#[pyfunction(signature = (roots, *, excluded_directories = None, excluded_files = None))]
fn export_source_identity(
    py: Python<'_>,
    roots: Vec<std::path::PathBuf>,
    excluded_directories: Option<Vec<std::path::PathBuf>>,
    excluded_files: Option<Vec<std::path::PathBuf>>,
) -> PyResult<String> {
    py.detach(|| {
        let mut excluded = excluded_directories.unwrap_or_default();
        if let Some(files) = excluded_files {
            excluded.extend(files);
        }
        if excluded.is_empty() {
            super::source_identity::source_identity(&roots)
        } else {
            super::source_identity::source_identity_excluding(&roots, &excluded)
        }
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn build_source_identity(py: Python<'_>) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    let result = pyo3::types::PyDict::new(py);
    result.set_item("helios", env!("FLARE_HELIOS_SOURCE_IDENTITY"))?;
    result.set_item("heliopause", env!("FLARE_HELIOPAUSE_SOURCE_IDENTITY"))?;
    Ok(result)
}

#[pyfunction]
fn embedded_publishers() -> PyResult<String> {
    let publishers = helios_core::runtime_core::embedded_publishers()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    serde_json::to_string(&publishers).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn validate_sampling(value: &serde_json::Value) -> super::Result<()> {
    let values = value
        .as_object()
        .ok_or_else(|| super::invalid("sampling defaults must be an object"))?;
    let names = [
        "temperature",
        "top_p",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
    ];
    let valid = |name: &str, value: &serde_json::Value| -> bool {
        if name == "top_k" {
            return value
                .as_i64()
                .is_some_and(|n| (-1..=i32::MAX as i64).contains(&n));
        }
        if name == "seed" {
            return value.as_u64().is_some();
        }
        let Some(v) = value.as_f64() else {
            return false;
        };
        v.is_finite()
            && v.abs() <= f32::MAX as f64
            && (!matches!(name, "temperature" | "top_p" | "repetition_penalty")
                || v >= f32::MIN_POSITIVE as f64)
            && (name != "top_p" || v <= 1.)
            && (name != "min_p" || (0. ..=1.).contains(&v))
    };
    for name in names.into_iter().chain(["top_k", "seed"]) {
        if !values.get(name).is_some_and(|v| valid(name, v)) {
            return Err(super::invalid("invalid recipe sampling defaults"));
        }
    }
    if let Some(ranges) = values.get("ranges") {
        let ranges = ranges
            .as_object()
            .ok_or_else(|| super::invalid("invalid sampling ranges"))?;
        for (name, bounds) in ranges {
            if name == "seed" || !names.contains(&name.as_str()) && name != "top_k" {
                return Err(super::invalid(format!("invalid sampling range for {name}")));
            }
            let min = bounds
                .get("min")
                .filter(|v| valid(name, v))
                .and_then(|v| v.as_f64());
            let max = bounds
                .get("max")
                .filter(|v| valid(name, v))
                .and_then(|v| v.as_f64());
            if !min.zip(max).is_some_and(|(min, max)| {
                min <= values[name].as_f64().unwrap() && values[name].as_f64().unwrap() <= max
            }) {
                return Err(super::invalid(format!("invalid sampling range for {name}")));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_metadata(request: &CaptureRequest) -> super::Result<()> {
    if let Some(server) = request.server.as_ref() {
        serving_metadata(&mut Default::default(), server)?;
    }
    Ok(())
}

pub(crate) fn serving_metadata(
    index: &mut super::wire::ModelIndex,
    server: &serde_json::Value,
) -> super::Result<serde_json::Map<String, serde_json::Value>> {
    use super::wire;
    let mut server = server
        .as_object()
        .ok_or_else(|| super::invalid("serving metadata must be an object"))?
        .clone();
    if server.contains_key("history_drafts") {
        return Err(super::invalid("history_drafts is unsupported and cannot be exported"));
    }
    let assets = server
        .remove("assets")
        .ok_or_else(|| super::invalid("serving assets are required"))?;
    let sampling = server
        .remove("sampling_defaults")
        .filter(|value| !value.is_null());
    let frontend = server
        .remove("frontend")
        .ok_or_else(|| super::invalid("frontend metadata is required"))?;
    if server.contains_key("generation_defaults") || server.contains_key("eos_token_ids") {
        return Err(super::invalid(
            "sampling and token defaults require typed core fields",
        ));
    }
    let preparation = server.remove("preparation_manifest");
    let rebuild = server.remove("rebuild_manifest");
    if preparation.is_some() && rebuild.is_some() {
        return Err(super::invalid(
            "cannot specify both preparation_manifest and deprecated rebuild_manifest",
        ));
    }
    let speculative_proposal_source = server
        .remove("speculative_proposal_source")
        .filter(|value| !value.is_null());
    let mut contract: super::wire::ServingContract = message("ServingContract", &server.into())?;
    let mode = contract
        .model_contract
        .as_ref()
        .map_or(
            helios_core::core::schema::ContractMode::Text,
            helios_core::core::schema::contract_mode,
        );
    let has_diffusion = matches!(
        mode,
        helios_core::core::schema::ContractMode::DiffusionOnly
            | helios_core::core::schema::ContractMode::Omni
    );
    let diffusion_only = mode == helios_core::core::schema::ContractMode::DiffusionOnly;
    if let Some(model_contract) = contract.model_contract.as_ref() {
        helios_core::runtime_core::validate_core_parameter_declarations(model_contract)?;
        if let Some(bounds) = model_contract.iteration_bounds.as_ref() {
            if !has_diffusion {
                return Err(super::invalid(
                    "iteration_bounds requires at least one diffusion graph",
                ));
            }
            let parsed = helios_core::model::contract::IterationBounds {
                default_steps: bounds.default_steps,
                min_steps: bounds.min_steps,
                max_steps: bounds.max_steps,
            };
            parsed
                .validate()
                .map_err(|error| super::invalid(error.to_string()))?;
        } else if has_diffusion {
            return Err(super::invalid(
                "diffusion model contract requires iteration_bounds",
            ));
        }
        let mut default_variant_kinds = std::collections::BTreeSet::new();
        for graph in &model_contract.graphs {
            let mut seen_outputs = std::collections::BTreeSet::new();
            for output in &graph.outputs {
                if output.buffer.is_empty() || !seen_outputs.insert(output.buffer.as_str()) {
                    return Err(super::invalid(
                        "graph outputs must have unique nonempty buffer names",
                    ));
                }
                let kind = helios_core::model::contract::OutputKind::try_from(output.kind)
                    .map_err(|error| super::invalid(error.to_string()))?;
                if kind.uses_frame_telemetry() {
                    if output.rate_hz != 0 || output.default_variant {
                        return Err(super::invalid(
                            "frame-telemetry outputs must have rate_hz == 0 and default_variant == false",
                        ));
                    }
                    let expected_buffer = match kind {
                        helios_core::model::contract::OutputKind::TextTokens => "completion_records",
                        helios_core::model::contract::OutputKind::Logprobs => "completion_logprobs",
                        helios_core::model::contract::OutputKind::PromptLogprobs => {
                            "prompt_logprobs"
                        }
                        _ => unreachable!(),
                    };
                    if output.buffer != expected_buffer {
                        return Err(super::invalid(format!(
                            "frame-telemetry output {kind:?} requires buffer {expected_buffer:?}"
                        )));
                    }
                } else {
                    let rated = matches!(
                        kind,
                        helios_core::model::contract::OutputKind::VideoRgbU8
                            | helios_core::model::contract::OutputKind::VideoNv12U8
                            | helios_core::model::contract::OutputKind::AudioPcmF32
                    );
                    if rated != (output.rate_hz > 0) {
                        return Err(super::invalid(
                            "rate_hz must be positive for video/audio outputs and zero otherwise",
                        ));
                    }
                    if output.default_variant && !default_variant_kinds.insert(kind as i32) {
                        return Err(super::invalid(
                            "at most one default_variant output is allowed per OutputKind",
                        ));
                    }
                }
            }
        }
    }
    if diffusion_only {
        if let Some(source) = speculative_proposal_source
            && source.as_str() != Some("")
        {
            return Err(super::invalid(
                "diffusion cores cannot declare speculative_proposal_source",
            ));
        }
        contract.speculative_proposal_source.clear();
    } else {
        if let Some(source) = speculative_proposal_source
            && source.as_str() != Some("mtp")
        {
            return Err(super::invalid("speculative_proposal_source must be mtp"));
        }
        contract.speculative_proposal_source = "mtp".into();
    }
    if let Some(sampling) = sampling {
        validate_sampling(&sampling)?;
        let sampling: wire::DefaultSamplingParameters =
            message("DefaultSamplingParameters", &sampling)?;
        helios_core::runtime_core::validate_sampling_defaults(&sampling)?;
        if sampling.seed.is_none()
            || sampling.temperature.is_none()
            || sampling.top_k.is_none()
            || sampling.top_p.is_none()
            || sampling.min_p.is_none()
            || sampling.repetition_penalty.is_none()
            || sampling.presence_penalty.is_none()
            || sampling.frequency_penalty.is_none()
        {
            return Err(super::invalid(
                "sampling defaults must explicitly declare every parameter",
            ));
        }
        index.sampling_defaults = Some(sampling);
    } else if !diffusion_only {
        return Err(super::invalid("sampling defaults are required"));
    } else {
        index.sampling_defaults = None;
    }
    let frontend: wire::FrontendSettings = message("FrontendSettings", &frontend)?;
    let prompt_encoder = super::wire::PromptEncoder::try_from(frontend.prompt_encoder)
        .map_err(|_| super::invalid("unsupported prompt encoder"))?;
    if !diffusion_only && prompt_encoder == super::wire::PromptEncoder::PromptRawText {
        return Err(super::invalid(
            "raw text prompt encoding is only supported for diffusion models",
        ));
    }
    let expected = if prompt_encoder == super::wire::PromptEncoder::PromptJinja {
        vec!["chat_template", "tokenizer"]
    } else {
        vec!["tokenizer"]
    };
    let assets = assets
        .as_object()
        .ok_or_else(|| super::invalid("serving assets must be an object"))?;
    let mut names = assets.keys().map(String::as_str).collect::<Vec<_>>();
    names.sort();
    if names != expected {
        return Err(super::invalid(
            "runtime assets must match the prompt encoder",
        ));
    }
    index.frontend = Some(frontend);
    if let Some(preparation) = preparation {
        let manifest: super::wire::PreparationManifest =
            message("PreparationManifest", &preparation)?;
        if manifest
            .parameters
            .iter()
            .any(|parameter| parameter.key == "speculation.history_drafts")
        {
            return Err(super::invalid(
                "history_drafts is unsupported and cannot be exported",
            ));
        }
        helios_core::runtime_core::validate_preparation_manifest(&manifest)?;
        index.preparation = Some(manifest);
    }
    if let Some(rebuild) = rebuild {
        #[allow(deprecated)]
        {
            if rebuild
                .get("speculation")
                .and_then(|s| s.get("history_drafts"))
                .is_some()
            {
                return Err(super::invalid(
                    "history_drafts is unsupported and cannot be exported",
                ));
            }
            let manifest: super::wire::RebuildManifest = message("RebuildManifest", &rebuild)?;
            if manifest.reproduction_args.iter().any(|arg| arg.is_empty()) {
                return Err(super::invalid("reproduction_args entries must be non-empty"));
            }
            index.rebuild = Some(manifest);
        }
    }
    index.contract = Some(contract);
    Ok(assets.clone())
}

#[pyfunction]
fn export_serving<'py>(
    py: Python<'py>,
    index: Vec<u8>,
    server: &str,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    use prost::Message;
    let server: serde_json::Value =
        serde_json::from_str(server).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let encoded = py
        .detach(|| -> super::Result<_> {
            let mut index = super::wire::ModelIndex::decode(index.as_slice())?;
            serving_metadata(&mut index, &server)?;
            Ok(index.encode_to_vec())
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(pyo3::types::PyBytes::new(py, &encoded))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_tuning_export_preserves_bindings_and_omits_process_handles() {
        let value = serde_json::json!({
            "abi_version": 6, "max_active": 1, "input_frame_bytes": 8, "buffers": [],
            "graphs": [{"name": "decode", "kind": "decode", "handle": 17,
                "tuned_bindings": [{"buffer": "winner", "tuning_graph": "tune"}]}],
            "tuning_graphs": [{"name": "tune", "handle": 18,
                "outputs": ["winner"], "status_buffer": "status"}]
        });
        let encoded = execution(&value, &[]).unwrap();
        assert_eq!(encoded.tuning_graphs[0].name, "tune");
        assert_eq!(encoded.tuning_graphs[0].outputs, ["winner"]);
        assert_eq!(encoded.tuning_graphs[0].status_buffer, "status");
        assert_eq!(encoded.graphs[0].tuned_bindings[0].tuning_graph, "tune");
        assert_eq!(encoded.graphs[0].tuned_bindings[0].buffer, "winner");
    }

    #[test]
    fn persistent_workers_export_resolves_stop_flag_and_rejects_invalid() {
        let host_alloc = super::super::Allocation {
            name: "host-0".into(),
            address: 0x0c00_0000_0000,
            nbytes: 4096,
            alignment: 4096,
            initialize: "snapshot".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "mapped_host".into(),
            snapshot_spans: None,
            sizing: None,
        };
        let dynamic_host_alloc = super::super::Allocation {
            name: "host-dynamic".into(),
            address: 0x0c00_0001_0000,
            nbytes: 4096,
            alignment: 4096,
            initialize: "zero".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "mapped_host".into(),
            snapshot_spans: None,
            sizing: Some(serde_json::json!({"capacity": "KV_PAGES", "unit_bytes": 4096, "maximum": 1})),
        };
        let dev_alloc = super::super::Allocation {
            name: "device-0".into(),
            address: 0x0800_0000_0000,
            nbytes: 4096,
            alignment: 4096,
            initialize: "snapshot".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "device".into(),
            snapshot_spans: None,
            sizing: None,
        };
        let allocs = [host_alloc, dynamic_host_alloc, dev_alloc];
        let value = serde_json::json!({
            "abi_version": 6, "max_active": 1, "input_frame_bytes": 8,
            "buffers": [
                {"name": "worker_ctrl", "address": 0x0c00_0000_0040u64, "nbytes": 128,
                 "dtype": "uint8", "shape": [128], "strides": [1]},
                {"name": "dev_buf", "address": 0x0800_0000_0000u64, "nbytes": 64,
                 "dtype": "uint8", "shape": [64], "strides": [1]}
            ],
            "graphs": [{"name": "decode", "kind": "decode", "handle": 11}],
            "tuning_graphs": [{"name": "tune", "handle": 12, "outputs": ["out"], "status_buffer": "status"}],
            "persistent_workers": [{
                "worker_sm_count": 8,
                "graph": "worker_launch",
                "handle": 99,
                "stop_flag": {"allocation": "worker_ctrl", "offset": 0}
            }]
        });
        let encoded = execution(&value, &allocs).unwrap();
        assert_eq!(encoded.persistent_workers.len(), 1);
        let pw = &encoded.persistent_workers[0];
        assert_eq!(pw.worker_sm_count, 8);
        assert_eq!(pw.graph, "worker_launch");
        let stop = pw.stop_flag.as_ref().expect("stop_flag present");
        assert_eq!(stop.allocation, "host-0");
        assert_eq!(stop.offset, 0x40);

        let mut direct_alloc = value.clone();
        direct_alloc["persistent_workers"][0]["stop_flag"] =
            serde_json::json!({"allocation": "host-0", "offset": 16});
        let direct = execution(&direct_alloc, &allocs).unwrap();
        let direct_stop = direct.persistent_workers[0].stop_flag.as_ref().unwrap();
        assert_eq!(direct_stop.allocation, "host-0");
        assert_eq!(direct_stop.offset, 16);

        let mut empty = value.clone();
        empty["persistent_workers"] = serde_json::json!([]);
        assert!(execution(&empty, &allocs).unwrap().persistent_workers.is_empty());

        let mut too_many = value.clone();
        let second = too_many["persistent_workers"][0].clone();
        too_many["persistent_workers"].as_array_mut().unwrap().push(second);
        let err = execution(&too_many, &allocs).unwrap_err().to_string();
        assert!(err.contains("at most one persistent worker"), "{err}");

        let mut bad_mem = value.clone();
        bad_mem["persistent_workers"][0]["stop_flag"]["allocation"] = serde_json::json!("dev_buf");
        assert!(execution(&bad_mem, &allocs).is_err());

        let mut bad_sized = value.clone();
        bad_sized["persistent_workers"][0]["stop_flag"]["allocation"] =
            serde_json::json!("host-dynamic");
        assert!(execution(&bad_sized, &allocs).is_err());

        let mut bad_align = value.clone();
        bad_align["persistent_workers"][0]["stop_flag"]["offset"] = serde_json::json!(2);
        assert!(execution(&bad_align, &allocs).is_err());

        let mut bad_oob = value.clone();
        bad_oob["persistent_workers"][0]["stop_flag"]["offset"] = serde_json::json!(128);
        assert!(execution(&bad_oob, &allocs).is_err());

        let mut bad_missing = value.clone();
        bad_missing["persistent_workers"][0]["stop_flag"]["allocation"] =
            serde_json::json!("missing");
        assert!(execution(&bad_missing, &allocs).is_err());

        let mut bad_sm = value.clone();
        bad_sm["persistent_workers"][0]["worker_sm_count"] = serde_json::json!(0);
        assert!(execution(&bad_sm, &allocs).is_err());

        let mut bad_serve_collision = value.clone();
        bad_serve_collision["persistent_workers"][0]["graph"] = serde_json::json!("decode");
        assert!(execution(&bad_serve_collision, &allocs).is_err());

        let mut bad_tune_collision = value.clone();
        bad_tune_collision["persistent_workers"][0]["graph"] = serde_json::json!("tune");
        assert!(execution(&bad_tune_collision, &allocs).is_err());
    }

    #[test]
    fn async_transfers_export_resolves_references_and_rejects_invalid() {
        let allocs = vec![
            super::super::Allocation {
                name: "host-0".into(),
                address: 0x10000,
                nbytes: 16384,
                alignment: 4096,
                initialize: "zero".into(),
                relocations: vec![],
                preserve_address: true,
                memory: "mapped_host".into(),
                snapshot_spans: None,
                sizing: None,
            },
            super::super::Allocation {
                name: "dev-pool".into(),
                address: 0x200000,
                nbytes: 0,
                alignment: 2 << 20,
                initialize: "zero".into(),
                relocations: vec![],
                preserve_address: true,
                memory: "device".into(),
                snapshot_spans: None,
                sizing: Some(serde_json::json!({
                    "capacity": "DEVICE_POOL",
                    "unit_bytes": 2 << 20,
                    "maximum": 64
                })),
            },
            super::super::Allocation {
                name: "dev-fixed".into(),
                address: 0x40000,
                nbytes: 4096,
                alignment: 256,
                initialize: "zero".into(),
                relocations: vec![],
                preserve_address: false,
                memory: "device".into(),
                snapshot_spans: None,
                sizing: None,
            },
        ];
        let min_ctrl = helios_core::async_transfer::required_control_bytes(64, 32).unwrap();
        let valid = serde_json::json!({
            "abi_version": 6,
            "max_active": 1,
            "input_frame_bytes": 16,
            "buffers": [
                {"name": "xfer_ctrl", "address": 0x10040, "nbytes": 8192, "dtype": "uint8", "shape": [8192], "strides": [1]},
                {"name": "xfer_comp", "address": 0x40010, "nbytes": 512, "dtype": "uint64", "shape": [64], "strides": [1]}
            ],
            "graphs": [{"name": "decode", "kind": "decode", "batch_capacity": 1, "token_capacity": 1, "input_bindings": []}],
            "async_transfers": [{
                "name": "weights",
                "device_pool": "dev-pool",
                "control": {"allocation": "xfer_ctrl", "offset": 64},
                "control_bytes": min_ctrl,
                "device_completions": {"allocation": "xfer_comp", "offset": 16},
                "completion_slots": 32,
                "ring_capacity": 64,
                "max_host_pool_bytes": 1 << 30,
                "alignment": 4096
            }]
        });
        let encoded = execution(&valid, &allocs).unwrap();
        assert_eq!(encoded.async_transfers.len(), 1);
        let ch = &encoded.async_transfers[0];
        assert_eq!(ch.name, "weights");
        assert_eq!(ch.device_pool, "dev-pool");
        assert_eq!(ch.control.as_ref().unwrap().allocation, "host-0");
        assert_eq!(ch.control.as_ref().unwrap().offset, 0x40 + 64);
        assert_eq!(ch.device_completions.as_ref().unwrap().allocation, "dev-fixed");
        assert_eq!(ch.device_completions.as_ref().unwrap().offset, 0x10 + 16);

        // Non-DEVICE_POOL pool must be rejected.
        let mut bad_pool = valid.clone();
        bad_pool["async_transfers"][0]["device_pool"] = serde_json::json!("dev-fixed");
        assert!(execution(&bad_pool, &allocs).is_err());

        // Control on device memory must be rejected.
        let mut bad_ctrl = valid.clone();
        bad_ctrl["async_transfers"][0]["control"]["allocation"] = serde_json::json!("xfer_comp");
        assert!(execution(&bad_ctrl, &allocs).is_err());

        // Control bytes below header + ring + completion slots must be rejected.
        let mut bad_size = valid.clone();
        bad_size["async_transfers"][0]["control_bytes"] = serde_json::json!(min_ctrl - 8);
        assert!(execution(&bad_size, &allocs).is_err());

        // Unaligned device_completions offset must be rejected.
        let mut bad_comp_align = valid.clone();
        bad_comp_align["async_transfers"][0]["device_completions"]["offset"] = serde_json::json!(4);
        assert!(execution(&bad_comp_align, &allocs).is_err());
    }

    #[test]
    fn grammar_delivery_null_rejects_graph_declaring_grammar_delivery() {
        let with_null = serde_json::json!({
            "abi_version": 6,
            "max_active": 1,
            "input_frame_bytes": 16,
            "buffers": [],
            "graphs": [{
                "name": "decode",
                "kind": "decode",
                "batch_capacity": 1,
                "token_capacity": 1,
                "grammar_delivery": true,
                "input_bindings": []
            }],
            "grammar_delivery": null
        });
        let err = execution(&with_null, &[]).unwrap_err().to_string();
        assert!(err.contains("grammar_delivery"), "{err}");

        let without_field = serde_json::json!({
            "abi_version": 6,
            "max_active": 1,
            "input_frame_bytes": 16,
            "buffers": [],
            "graphs": [{
                "name": "decode",
                "kind": "decode",
                "batch_capacity": 1,
                "token_capacity": 1,
                "grammar_delivery": true,
                "input_bindings": []
            }]
        });
        assert!(execution(&without_field, &[]).is_err());
    }

    fn rebuild_catalog() -> (super::super::wire::RebuildWeights, Vec<super::super::wire::Allocation>) {
        use super::super::wire;
        (wire::RebuildWeights {
            version: 1,
            tensors: vec![wire::RebuildTensor {
                name: "weight".into(), dtype: "float32".into(), element_bytes: 4,
                shape: vec![4], stride: vec![1],
                storage: Some(wire::Reference { allocation: "weights".into(), offset: 0 }),
                ..Default::default()
            }],
            unavailable: vec!["discarded".into()],
        }, vec![wire::Allocation { name: "weights".into(), nbytes: 64, ..Default::default() }])
    }
    #[test]
    fn rebuild_weight_validation_preserves_scalar_strided_and_broadcast_views() {
        let (catalog, allocations) = rebuild_catalog();
        for (shape, stride) in [(vec![], vec![]), (vec![2, 3], vec![1, 2]),
            (vec![u64::MAX], vec![0])] {
            let mut catalog = catalog.clone();
            catalog.tensors[0].shape = shape;
            catalog.tensors[0].stride = stride;
            catalog.tensors[0].storage.as_mut().unwrap().offset = 16;
            validate_rebuild_weights(&catalog, &allocations).unwrap();
        }
    }
    #[test]
    fn rebuild_weight_validation_rejects_malformed_catalogs_and_checked_extent_overflow() {
        let (catalog, allocations) = rebuild_catalog();
        for change in 0..19 {
            let mut catalog = catalog.clone();
            let mut allocations = allocations.clone();
            match change {
                0 => catalog.version = 99,
                1 => catalog.tensors[0].name.clear(),
                2 => catalog.tensors.push(catalog.tensors[0].clone()),
                3 => catalog.tensors[0].storage = None,
                4 => catalog.tensors[0].dtype = "unknown".into(),
                5 => catalog.tensors[0].element_bytes = 8,
                6 => catalog.tensors[0].stride.clear(),
                7 => catalog.tensors[0].shape[0] = 0,
                8 => catalog.tensors[0].storage.as_mut().unwrap().allocation = "absent".into(),
                9 => allocations[0].sizing = Some(Default::default()),
                10 => allocations[0].memory = super::super::wire::Memory::Peer as i32,
                11 => catalog.tensors[0].storage.as_mut().unwrap().offset = 49,
                12 => catalog.unavailable.push(String::new()),
                13 => catalog.unavailable.push("weight".into()),
                14 => catalog.unavailable.push("discarded".into()),
                15 => { catalog.tensors[0].shape = vec![u64::MAX]; catalog.tensors[0].stride = vec![u64::MAX]; },
                16 => { catalog.tensors[0].shape = vec![u64::MAX, 2]; catalog.tensors[0].stride = vec![1, 1]; },
                17 => { catalog.tensors[0].shape = vec![u64::MAX]; catalog.tensors[0].stride = vec![1]; },
                18 => catalog.tensors[0].storage.as_mut().unwrap().offset = u64::MAX - 3,
                _ => unreachable!(),
            }
            assert!(validate_rebuild_weights(&catalog, &allocations).is_err(), "change {change}");
        }
    }
    #[test]
    fn native_rank_emission_validates_resolved_rebuild_weights() {
        let request: super::super::CaptureRequest = serde_json::from_value(serde_json::json!({
            "path":"unused", "context":0, "graphs":[], "allocations":[], "execution":null,
            "server":null, "core_data":null,
            "rebuild_weights":{"version":1,"tensors":[{"name":"weight","dtype":"float32",
                "element_bytes":4,"shape":[4],"stride":[1],"address":4096,"extent":16}],"unavailable":[]}
        })).unwrap();
        let (_, allocations) = rebuild_catalog();
        let output = super::super::RankOutput {
            hardware: None,
            payload_leases: Default::default(),
            index: super::super::wire::ModelIndex {
                version: 4, ranks: vec![super::super::wire::BundleIndex { allocations, ..Default::default() }],
                ..Default::default()
            },
            allocations: vec![serde_json::from_value(serde_json::json!({"name":"weights","address":4096,"nbytes":64})).unwrap()],
            payload: vec![], module_globals: vec![], external: vec![], staging: None,
            weight_payload: None, external_extents: vec![], strided_initializers: vec![], deployment_id: None,
        };
        let mut valid = output.clone();
        finish_rank(&request, &mut valid).unwrap();
        let tensor = &valid.index.ranks[0].rebuild_weights.as_ref().unwrap().tensors[0];
        assert_eq!(tensor.storage.as_ref().unwrap().allocation, "weights");
        for change in 0..6 {
            let mut request = request.clone();
            let weights = request.rebuild_weights.as_mut().unwrap();
            match change {
                0 => weights["version"] = 99.into(),
                1 => weights["tensors"][0]["dtype"] = "unknown".into(),
                2 => weights["tensors"][0]["shape"] = serde_json::json!([17]),
                3 => {
                    let tensor = weights["tensors"][0].clone();
                    weights["tensors"].as_array_mut().unwrap().push(tensor);
                },
                4 => weights["unavailable"] = serde_json::json!(["weight"]),
                5 => weights["tensors"][0]["stride"] = serde_json::json!([]),
                _ => unreachable!(),
            }
            let mut invalid = output.clone();
            assert!(finish_rank(&request, &mut invalid).is_err(), "change {change}");
            assert!(invalid.index.ranks[0].rebuild_weights.is_none());
        }
    }
    fn sampling() -> serde_json::Value {
        serde_json::json!({"seed":0,"temperature":1.,"top_k":-1,"top_p":1.,"min_p":0.,"repetition_penalty":1.,"presence_penalty":0.,"frequency_penalty":0.})
    }
    #[test]
    fn sampling_metadata_rejects_double_precision_out_of_range_before_float_rounding() {
        for (name, value) in [
            ("top_p", serde_json::json!(1.0000000001)),
            ("temperature", serde_json::json!(0.)),
            ("top_k", serde_json::json!(1.5)),
            ("seed", serde_json::json!(-1)),
        ] {
            let mut input = sampling();
            input[name] = value;
            assert!(validate_sampling(&input).is_err());
        }
        let mut input = sampling();
        input["ranges"] = serde_json::json!({"temperature":{"min":0.5,"max":2.}});
        assert!(validate_sampling(&input).is_ok());
        input["ranges"]["temperature"]["min"] = serde_json::json!(1.1);
        assert!(validate_sampling(&input).is_err());
    }
    #[test]
    fn native_metadata_parser_preserves_enum_oneof_and_explicit_defaults() {
        let input = serde_json::json!({"image":{"glm":{}},"prompt_encoder":"DEEPSEEK_V4","eos_token_ids":[2]});
        let parsed: super::super::wire::FrontendSettings =
            message("FrontendSettings", &input).unwrap();
        assert_eq!(parsed.prompt_encoder, 1);
        assert!(matches!(
            parsed.image.unwrap().profile,
            Some(super::super::wire::image_settings::Profile::Glm(_))
        ));
        let parsed: super::super::wire::ServingContract =
            message("ServingContract", &serde_json::json!({"max_active":0})).unwrap();
        assert_eq!(parsed.max_active, Some(0));
        assert!(
            message::<super::super::wire::ServingContract>(
                "ServingContract",
                &serde_json::json!({"scheduler_policy":"model"})
            )
            .is_err()
        );
    }
    #[test]
    fn export_rejects_unsupported_history_and_copy_proposal_settings() {
        for enabled in [false, true] {
            let mut index = super::super::wire::ModelIndex::default();
            let error = serving_metadata(&mut index, &serde_json::json!({"history_drafts": enabled})).unwrap_err();
            assert!(error.to_string().contains("unsupported and cannot be exported"));
            assert!(index.contract.is_none());
        }
        let mut index = super::super::wire::ModelIndex::default();
        let error = serving_metadata(
            &mut index,
            &serde_json::json!({
                "model_id": "test/model",
                "frontend": {"eos_token_ids": [1]},
                "sampling_defaults": {
                    "seed": 0, "temperature": 1.0, "top_k": -1, "top_p": 1.0,
                    "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
                    "frequency_penalty": 0.0
                },
                "assets": {"chat_template": "t", "tokenizer": "k"},
                "speculative_proposal_source": "copy"
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("speculative_proposal_source must be mtp"));
    }
    #[test]
    #[allow(deprecated)]
    fn export_embeds_reproduction_arguments_and_rejects_empty_entries() {
        let base = || {
            serde_json::json!({
                "model_id": "test/model",
                "frontend": {"eos_token_ids": [1]},
                "sampling_defaults": {
                    "seed": 0, "temperature": 1.0, "top_k": -1, "top_p": 1.0,
                    "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
                    "frequency_penalty": 0.0
                },
                "assets": {"chat_template": "t", "tokenizer": "k"},
                "preparation_manifest": {
                    "version": 1,
                    "recipe": "kimi31",
                    "reproduction_args": [
                        "ignition", "export", "moonshotai/Kimi-K3.1-Pro@d9e99b07",
                        "--gpus", "0-15", "--online-mxfp8", "--online-mxfp8-scope", "kda-input"
                    ],
                    "parameters": [
                        {"key": "autotune_effort", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"string_value": "default"}},
                        {"key": "lock_gpu_clocks", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": true}},
                        {"key": "native_dense_activations", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": true}},
                        {"key": "prompt_logprobs", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": true}}
                    ]
                }
            })
        };
        let mut index = super::super::wire::ModelIndex::default();
        serving_metadata(&mut index, &base()).unwrap();
        assert!(index.rebuild.is_none());
        let preparation = index.preparation.expect("preparation manifest embedded");
        assert_eq!(preparation.recipe, "kimi31");
        assert_eq!(preparation.parameters.len(), 4);
        assert_eq!(
            preparation.reproduction_args,
            vec![
                "ignition", "export", "moonshotai/Kimi-K3.1-Pro@d9e99b07",
                "--gpus", "0-15", "--online-mxfp8", "--online-mxfp8-scope", "kda-input"
            ]
        );

        let mut bad = base();
        bad["preparation_manifest"]["reproduction_args"] = serde_json::json!(["ignition", ""]);
        let mut index = super::super::wire::ModelIndex::default();
        let error = serving_metadata(&mut index, &bad).unwrap_err();
        assert!(error.to_string().contains("reproduction_args"));

        let mut unsorted = base();
        unsorted["preparation_manifest"]["parameters"] = serde_json::json!([
            {"key": "z_param", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": true}},
            {"key": "a_param", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": false}}
        ]);
        let mut index = super::super::wire::ModelIndex::default();
        assert!(serving_metadata(&mut index, &unsorted).is_err());

        let mut both = base();
        both["rebuild_manifest"] = serde_json::json!({"version": 1, "recipe": "kimi31"});
        let mut index = super::super::wire::ModelIndex::default();
        assert!(serving_metadata(&mut index, &both).is_err());

        let mut history = base();
        history["preparation_manifest"]["parameters"] = serde_json::json!([
            {"key": "speculation.history_drafts", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": true}}
        ]);
        let mut index = super::super::wire::ModelIndex::default();
        assert!(
            serving_metadata(&mut index, &history)
                .unwrap_err()
                .to_string()
                .contains("unsupported and cannot be exported")
        );
    }
    #[test]
    fn execution_buffers_resolve_allocation_relative_offsets() {
        let allocation = super::super::Allocation {
            name: "storage".into(),
            address: 4096,
            nbytes: 512,
            alignment: 256,
            initialize: "snapshot".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "device".into(),
            snapshot_spans: None,
            sizing: None,
        };
        let input = serde_json::json!({"abi_version":6,"context":42,"device":0,"buffers":[{"name":"token","address":4128,"nbytes":4,"dtype":"int32","shape":[1],"strides":[1]}],"graphs":[{"name":"verify","kind":"speculative","handle":123,"token_capacity":3,"draft_tokens":2,"packed_token_capacity":3,"confidence_width":0}]});
        let parsed = execution(&input, &[allocation]).unwrap();
        assert_eq!(parsed.buffers[0].reference.as_ref().unwrap().offset, 32);
        assert_eq!(parsed.graphs[0].draft_tokens, Some(2));
        assert_eq!(parsed.graphs[0].verify_tokens, Some(3));
    }
}

#[pyfunction]
fn export_synchronize(py: Python<'_>, context: usize, owners: Py<PyAny>) -> PyResult<()> {
    if owners.bind(py).is_none() {
        return Err(PyValueError::new_err(
            "CUDA drain requires retained preparation owners",
        ));
    }
    let mut lease = OwnerLease(Some(owners));
    py.detach(|| super::capture::drain_context(context))
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "export CUDA drain failed; preparation owners retained: {e}"
            ))
        })?;
    drop(lease.take_after_drain());
    Ok(())
}

fn write_asset(
    stage: &std::path::Path,
    name: &str,
    asset: &serde_json::Value,
    ranks: usize,
) -> super::Result<(std::path::PathBuf, u64, String)> {
    use sha2::{Digest, Sha256};
    use std::io::Write;
    let path = stage.join(format!("asset-{name}.bin"));
    let mut output = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?;
    let mut digest = Sha256::new();
    let mut length = 0;
    match (
        asset.get("path").and_then(|v| v.as_str()),
        asset.get("text").and_then(|v| v.as_str()),
    ) {
        (Some(source), None) => {
            let nbytes = std::fs::metadata(source)?.len();
            let source = super::io::Source::open(std::path::Path::new(source), 0, nbytes)?;
            let budget = super::io::IoBudget::for_ranks(ranks)?;
            budget.scan(&source, |bytes| {
                digest.update(bytes);
                output.write_all(bytes)?;
                length += bytes.len() as u64;
                Ok(())
            })?;
        }
        (None, Some(text)) => {
            output.write_all(text.as_bytes())?;
            digest.update(text.as_bytes());
            length = text.len() as u64;
        }
        _ => {
            return Err(super::invalid(
                "asset requires exactly one file path or text value",
            ));
        }
    }
    output.sync_all()?;
    let digest = format!("{:x}", digest.finalize());
    if asset
        .get("sha256")
        .and_then(|v| v.as_str())
        .is_some_and(|expected| expected != digest)
    {
        return Err(super::invalid(
            "frontend asset digest differs from preparation metadata",
        ));
    }
    Ok((path, length, digest))
}

#[cfg(test)]
mod asset_tests {
    #[test]
    fn copied_and_inline_frontend_assets_hash_the_exact_staged_bytes() {
        use sha2::{Digest, Sha256};
        let root = tempfile::tempdir().unwrap();
        let bytes = b"{{ messages }}\n";
        let source = root.path().join("template.jinja");
        std::fs::write(&source, bytes).unwrap();
        let expected = format!("{:x}", Sha256::digest(bytes));
        let (copied, nbytes, digest) = super::write_asset(
            root.path(),
            "copied",
            &serde_json::json!({"path":source,"sha256":expected}),
            1,
        )
        .unwrap();
        assert_eq!(std::fs::read(copied).unwrap(), bytes);
        assert_eq!(nbytes, bytes.len() as u64);
        assert_eq!(digest, expected);
        let (inline, _, digest) = super::write_asset(
            root.path(),
            "inline",
            &serde_json::json!({"text":"{{ messages }}\n"}),
            1,
        )
        .unwrap();
        assert_eq!(std::fs::read(inline).unwrap(), bytes);
        assert_eq!(digest, expected);
        assert!(
            super::write_asset(
                root.path(),
                "invalid",
                &serde_json::json!({"path":source,"sha256":"wrong"}),
                1
            )
            .is_err()
        );
    }

    #[test]
    fn serving_metadata_round_trips_and_validates_core_parameters() {
        let base_server = |core_parameters: serde_json::Value| {
            serde_json::json!({
                "model_id": "test/model",
                "identity": "test/model",
                "max_sequence_tokens": 128,
                "prefill_chunk_size": 64,
                "pages": 4,
                "state_rows": 4,
                "page_tokens": 64,
                "assets": {"tokenizer": {"path": "/tmp/tok.json", "sha256": "00"}},
                "sampling_defaults": {
                    "seed": 0, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
                    "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
                    "frequency_penalty": 0.0
                },
                "frontend": {"prompt_encoder": 1, "eos_token_ids": [2]},
                "model_contract": {
                    "version": 3,
                    "vocabulary": 100,
                    "input_vocabulary": 100,
                    "core_parameters": core_parameters,
                    "graphs": [{
                        "graph": "decode",
                        "kind": 5,
                        "inputs": [{
                            "buffer": "request_gain",
                            "source": 43,
                            "indexing": 3,
                            "value_offset": 0,
                            "padding": 0,
                            "tensor": "",
                            "parameter": "gain"
                        }],
                        "state_rows_per_request": 1
                    }]
                }
            })
        };
        let mut index = super::super::wire::ModelIndex::default();
        super::serving_metadata(
            &mut index,
            &base_server(serde_json::json!([
                {"name": "gain", "default_value": 0.5, "range": {"min": 0.0, "max": 1.0}},
                {"name": "offset", "default_value": 0.0}
            ])),
        )
        .unwrap();
        let contract = index.contract.unwrap().model_contract.unwrap();
        assert_eq!(contract.core_parameters.len(), 2);
        assert_eq!(contract.core_parameters[0].name, "gain");
        assert_eq!(contract.core_parameters[0].default_value, Some(0.5));
        assert_eq!(contract.core_parameters[1].range, None);
        assert_eq!(contract.graphs[0].inputs[0].source, 43);
        assert_eq!(contract.graphs[0].inputs[0].parameter, "gain");

        for invalid in [
            serde_json::json!([{"name": "gain"}]),
            serde_json::json!([{"name": "", "default_value": 0.0}]),
            serde_json::json!([{"name": "gain", "default_value": 2.0, "range": {"min": 0.0, "max": 1.0}}]),
            serde_json::json!([
                {"name": "gain", "default_value": 0.0},
                {"name": "gain", "default_value": 0.5}
            ]),
        ] {
            let mut bad = super::super::wire::ModelIndex::default();
            assert!(super::serving_metadata(&mut bad, &base_server(invalid)).is_err());
        }
    }

    #[test]
    fn persistent_worker_resolves_metrics_buffer_and_validates_alignment() {
        let allocations = vec![super::super::Allocation {
            name: "host-0".into(),
            address: 0xc00_0000_0000,
            nbytes: 4096,
            alignment: 4096,
            initialize: "zero".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "mapped_host".into(),
            snapshot_spans: None,
            sizing: None,
        }];
        let base_execution = |metrics: serde_json::Value, metrics_count: serde_json::Value| {
            serde_json::json!({
                "buffers": [
                    {
                        "name": "worker_stop",
                        "dtype": "uint32",
                        "shape": [1],
                        "strides": [1],
                        "nbytes": 4,
                        "reference": {"allocation": "host-0", "offset": 64}
                    },
                    {
                        "name": "worker_metrics",
                        "dtype": "uint64",
                        "shape": [8],
                        "strides": [1],
                        "nbytes": 64,
                        "reference": {"allocation": "host-0", "offset": 128}
                    }
                ],
                "graphs": [],
                "persistent_workers": [{
                    "worker_sm_count": 2,
                    "graph": "worker_loop",
                    "stop_flag": {"allocation": "worker_stop", "offset": 0},
                    "metrics": metrics,
                    "metrics_count": metrics_count
                }]
            })
        };
        let resolved = super::execution(
            &base_execution(
                serde_json::json!({"allocation": "worker_metrics", "offset": 16}),
                serde_json::json!(4),
            ),
            &allocations,
        )
        .unwrap();
        let worker = &resolved.persistent_workers[0];
        let stop = worker.stop_flag.as_ref().unwrap();
        assert_eq!(stop.allocation, "host-0");
        assert_eq!(stop.offset, 64);
        let metrics = worker.metrics.as_ref().unwrap();
        assert_eq!(metrics.allocation, "host-0");
        assert_eq!(metrics.offset, 144);
        assert_eq!(worker.metrics_count, 4);

        // Unaligned metrics offset, missing count, or count without metrics must fail.
        assert!(
            super::execution(
                &base_execution(
                    serde_json::json!({"allocation": "worker_metrics", "offset": 4}),
                    serde_json::json!(2),
                ),
                &allocations,
            )
            .is_err()
        );
        assert!(
            super::execution(
                &base_execution(
                    serde_json::json!({"allocation": "worker_metrics", "offset": 0}),
                    serde_json::json!(0),
                ),
                &allocations,
            )
            .is_err()
        );
        assert!(
            super::execution(
                &base_execution(serde_json::Value::Null, serde_json::json!(2)),
                &allocations,
            )
            .is_err()
        );
    }

    #[test]
    fn diffusion_serving_metadata_and_execution_round_trip_without_sampling_defaults() {
        let base_diffusion_server = || {
            serde_json::json!({
                "model_id": "test/diffusion-model",
                "identity": "0000000000000000000000000000000000000000000000000000000000000000",
                "max_sequence_tokens": 512,
                "prefill_chunk_size": 0,
                "pages": 0,
                "state_rows": 2,
                "snapshots": 0,
                "page_tokens": 0,
                "assets": {"tokenizer": {"text": "{}"}},
                "frontend": {
                    "tokenizer": {"eos_token": "</s>"},
                    "prompt_encoder": "PROMPT_RAW_TEXT",
                    "eos_token_ids": []
                },
                "model_contract": {
                    "version": 3,
                    "vocabulary": 0,
                    "input_vocabulary": 32000,
                    "vision": {
                        "feature_slots": 0,
                        "features_per_request": 0,
                        "max_images": 0,
                        "patches_per_feature": 0,
                        "patch_capacities": []
                    },
                    "cache": {"page_tokens": 0, "regions": [], "page_tables": []},
                    "frontend": {
                        "position_dimensions": 0,
                        "rejected_tokens": [],
                        "assistant_marker": "",
                        "message_end_markers": []
                    },
                    "core_parameters": [
                        {"name": "guidance_scale", "default_value": 4.0, "range": {"min": 1.0, "max": 20.0}}
                    ],
                    "iteration_bounds": {
                        "default_steps": 28,
                        "min_steps": 4,
                        "max_steps": 50
                    },
                    "graphs": [
                        {
                            "graph": "encode_b1",
                            "kind": "DIFFUSION_ENCODE",
                            "inputs": [
                                {"buffer": "token_ids", "source": "PROMPT_TOKEN", "indexing": "PACKED_TOKEN", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "query_lengths", "source": "QUERY_LENGTH", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "prefill_positions", "source": "PROMPT_POSITION", "indexing": "PACKED_TOKEN", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "vision_token_indices", "source": "IMAGE_FEATURE_INDEX", "indexing": "PACKED_TOKEN", "value_offset": 0, "padding": -1, "tensor": ""},
                                {"buffer": "vision_feature_slot", "source": "IMAGE_FEATURE_SLOT", "indexing": "SCALAR", "value_offset": 0, "padding": -1, "tensor": ""}
                            ],
                            "outputs": [],
                            "state_rows_per_request": 1
                        },
                        {
                            "graph": "denoise_b1",
                            "kind": "DIFFUSION_DENOISE",
                            "inputs": [
                                {"buffer": "step_idx", "source": "DIFFUSION_STEP_INDEX", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "step_cnt", "source": "DIFFUSION_STEP_COUNT", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "img_w", "source": "IMAGE_WIDTH", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "img_h", "source": "IMAGE_HEIGHT", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": ""},
                                {"buffer": "cfg_scale", "source": "CORE_PARAMETER", "indexing": "SUBMISSION_ROW", "value_offset": 0, "padding": 0, "tensor": "", "parameter": "guidance_scale"}
                            ],
                            "outputs": [],
                            "state_rows_per_request": 1
                        },
                        {
                            "graph": "decode_b1_1024x512",
                            "kind": "DIFFUSION_DECODE",
                            "inputs": [],
                            "outputs": [
                                {"buffer": "rgb_landscape", "kind": "IMAGE_RGB_U8", "rate_hz": 0, "default_variant": true}
                            ],
                            "state_rows_per_request": 1
                        }
                    ]
                }
            })
        };

        let mut index = super::super::wire::ModelIndex::default();
        let assets = super::serving_metadata(&mut index, &base_diffusion_server()).unwrap();
        assert_eq!(assets.len(), 1);
        assert!(assets.contains_key("tokenizer"));
        assert!(index.sampling_defaults.is_none());
        let frontend = index.frontend.as_ref().unwrap();
        assert_eq!(
            frontend.prompt_encoder,
            super::super::wire::PromptEncoder::PromptRawText as i32
        );
        assert!(frontend.eos_token_ids.is_empty());
        let contract = index.contract.as_ref().unwrap();
        assert!(contract.speculative_proposal_source.is_empty());
        let model = contract.model_contract.as_ref().unwrap();
        let bounds = model.iteration_bounds.as_ref().unwrap();
        assert_eq!((bounds.default_steps, bounds.min_steps, bounds.max_steps), (28, 4, 50));
        assert_eq!(model.graphs[0].kind, super::super::wire::GraphOperation::DiffusionEncode as i32);
        assert_eq!(model.graphs[1].kind, super::super::wire::GraphOperation::DiffusionDenoise as i32);
        assert_eq!(model.graphs[2].kind, super::super::wire::GraphOperation::DiffusionDecode as i32);
        assert_eq!(model.graphs[2].outputs.len(), 1);
        assert_eq!(model.graphs[2].outputs[0].buffer, "rgb_landscape");
        assert_eq!(model.graphs[2].outputs[0].kind, super::super::wire::OutputKind::ImageRgbU8 as i32);
        assert!(model.graphs[2].outputs[0].default_variant);
        assert_eq!(model.graphs[0].inputs[0].source, super::super::wire::ValueSource::PromptToken as i32);
        assert_eq!(model.graphs[0].inputs[1].source, super::super::wire::ValueSource::QueryLength as i32);
        assert_eq!(model.graphs[0].inputs[2].source, super::super::wire::ValueSource::PromptPosition as i32);
        assert_eq!(model.graphs[0].inputs[3].source, super::super::wire::ValueSource::ImageFeatureIndex as i32);
        assert_eq!(model.graphs[0].inputs[4].source, super::super::wire::ValueSource::ImageFeatureSlot as i32);
        assert_eq!(model.graphs[1].inputs[0].source, super::super::wire::ValueSource::DiffusionStepIndex as i32);
        assert_eq!(model.graphs[1].inputs[1].source, super::super::wire::ValueSource::DiffusionStepCount as i32);
        assert_eq!(model.graphs[1].inputs[2].source, super::super::wire::ValueSource::ImageWidth as i32);
        assert_eq!(model.graphs[1].inputs[3].source, super::super::wire::ValueSource::ImageHeight as i32);
        assert_eq!(model.graphs[1].inputs[4].source, super::super::wire::ValueSource::CoreParameter as i32);

        // PROMPT_JINJA still requires both chat_template and tokenizer on diffusion cores.
        let mut jinja = base_diffusion_server();
        jinja["frontend"]["prompt_encoder"] = serde_json::json!("PROMPT_JINJA");
        assert!(super::serving_metadata(&mut Default::default(), &jinja).is_err());
        jinja["assets"]["chat_template"] = serde_json::json!({"text": "{{ prompt }}"});
        super::serving_metadata(&mut Default::default(), &jinja).unwrap();

        // Reject chat_template asset with PROMPT_RAW_TEXT.
        let mut raw_extra_asset = base_diffusion_server();
        raw_extra_asset["assets"]["chat_template"] = serde_json::json!({"text": "{{ prompt }}"});
        assert!(super::serving_metadata(&mut Default::default(), &raw_extra_asset).is_err());

        // Reject speculative_proposal_source on diffusion cores.
        let mut with_spec = base_diffusion_server();
        with_spec["speculative_proposal_source"] = serde_json::json!("mtp");
        assert!(super::serving_metadata(&mut Default::default(), &with_spec).is_err());

        // Reject invalid sampling_defaults when present on diffusion cores.
        let mut bad_sampling = base_diffusion_server();
        bad_sampling["sampling_defaults"] = serde_json::json!({"temperature": -1.0});
        assert!(super::serving_metadata(&mut Default::default(), &bad_sampling).is_err());

        // Reject invalid or missing iteration_bounds on diffusion cores.
        let mut bad_bounds = base_diffusion_server();
        bad_bounds["model_contract"]["iteration_bounds"]["default_steps"] = serde_json::json!(99);
        assert!(super::serving_metadata(&mut Default::default(), &bad_bounds).is_err());

        let mut missing_bounds = base_diffusion_server();
        missing_bounds["model_contract"]
            .as_object_mut()
            .unwrap()
            .remove("iteration_bounds");
        assert!(super::serving_metadata(&mut Default::default(), &missing_bounds).is_err());

        // Reject invalid OutputBinding declarations (rate_hz on image, default_variant on frame telemetry, wrong telemetry buffer).
        let mut bad_rate = base_diffusion_server();
        bad_rate["model_contract"]["graphs"][2]["outputs"][0]["rate_hz"] = serde_json::json!(24);
        assert!(super::serving_metadata(&mut Default::default(), &bad_rate).is_err());

        let mut bad_telemetry_default = base_diffusion_server();
        bad_telemetry_default["model_contract"]["graphs"][2]["outputs"] = serde_json::json!([
            {"buffer": "completion_records", "kind": "TEXT_TOKENS", "rate_hz": 0, "default_variant": true}
        ]);
        assert!(super::serving_metadata(&mut Default::default(), &bad_telemetry_default).is_err());

        let mut bad_telemetry_buf = base_diffusion_server();
        bad_telemetry_buf["model_contract"]["graphs"][2]["outputs"] = serde_json::json!([
            {"buffer": "wrong_name", "kind": "LOGPROBS", "rate_hz": 0, "default_variant": false}
        ]);
        assert!(super::serving_metadata(&mut Default::default(), &bad_telemetry_buf).is_err());

        // Text-generation cores accept TEXT_TOKENS / LOGPROBS / PROMPT_LOGPROBS, require sampling_defaults, and reject PROMPT_RAW_TEXT.
        let mut text_core = serde_json::json!({
            "model_id": "test/text-model",
            "identity": "0000000000000000000000000000000000000000000000000000000000000000",
            "max_sequence_tokens": 512,
            "prefill_chunk_size": 64,
            "pages": 8,
            "state_rows": 2,
            "snapshots": 0,
            "page_tokens": 64,
            "assets": {"tokenizer": {"text": "{}"}},
            "frontend": {"prompt_encoder": "DEEPSEEK_V4", "eos_token_ids": [2]},
            "model_contract": {
                "version": 3,
                "vocabulary": 32000,
                "input_vocabulary": 32000,
                "cache": {"page_tokens": 64, "regions": [], "page_tables": []},
                "frontend": {"assistant_marker": "<assistant>"},
                "graphs": [
                    {
                        "graph": "scored_prefill",
                        "kind": "SCORED_PREFILL",
                        "outputs": [
                            {"buffer": "completion_records", "kind": "TEXT_TOKENS"},
                            {"buffer": "completion_logprobs", "kind": "LOGPROBS"},
                            {"buffer": "prompt_logprobs", "kind": "PROMPT_LOGPROBS"}
                        ],
                        "state_rows_per_request": 1
                    }
                ]
            }
        });
        let err = super::serving_metadata(&mut Default::default(), &text_core)
            .unwrap_err()
            .to_string();
        assert!(err.contains("sampling defaults are required"), "{err}");

        text_core["sampling_defaults"] = serde_json::json!({
            "seed": 0, "temperature": 1.0, "top_k": -1, "top_p": 1.0,
            "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0
        });
        let mut text_index = super::super::wire::ModelIndex::default();
        super::serving_metadata(&mut text_index, &text_core).unwrap();
        let text_outputs = &text_index
            .contract
            .unwrap()
            .model_contract
            .unwrap()
            .graphs[0]
            .outputs;
        assert_eq!(text_outputs.len(), 3);
        assert_eq!(text_outputs[0].kind, super::super::wire::OutputKind::TextTokens as i32);
        assert_eq!(text_outputs[1].kind, super::super::wire::OutputKind::Logprobs as i32);
        assert_eq!(text_outputs[2].kind, super::super::wire::OutputKind::PromptLogprobs as i32);

        let mut text_raw = text_core;
        text_raw["frontend"]["prompt_encoder"] = serde_json::json!("PROMPT_RAW_TEXT");
        let err = super::serving_metadata(&mut Default::default(), &text_raw)
            .unwrap_err()
            .to_string();
        assert!(err.contains("raw text prompt encoding"), "{err}");

        // Execution serialization preserves generic output_bindings across diffusion_decode and non-diffusion graphs.
        let rgb_bytes = 1024u64 * 512 * 3;
        let audio_bytes = 2u64 * 1024 * 4;
        let alloc = super::super::Allocation {
            name: "device-0".into(),
            address: 0x10_0000,
            nbytes: rgb_bytes + audio_bytes + 4096,
            alignment: 256,
            initialize: "zero".into(),
            relocations: vec![],
            preserve_address: true,
            memory: "device".into(),
            snapshot_spans: None,
            sizing: None,
        };
        let exec_json = serde_json::json!({
            "abi_version": 6,
            "max_active": 1,
            "input_frame_bytes": 64,
            "buffers": [
                {
                    "name": "rgb_landscape",
                    "address": 0x10_0000u64,
                    "nbytes": rgb_bytes,
                    "dtype": "uint8",
                    "shape": [1, 512, 1024, 3],
                    "strides": [rgb_bytes, 1024 * 3, 3, 1]
                },
                {
                    "name": "audio_pcm",
                    "address": 0x10_0000u64 + rgb_bytes,
                    "nbytes": audio_bytes,
                    "dtype": "float32",
                    "shape": [1, 2, 1024],
                    "strides": [2048, 1024, 1]
                }
            ],
            "graphs": [
                {
                    "name": "decode_audio",
                    "kind": "decode",
                    "handle": 1,
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "output_bindings": [
                        {"buffer_name": "audio_pcm", "rank_zero_only": true}
                    ]
                },
                {
                    "name": "decode_b1_1024x512",
                    "kind": "diffusion_decode",
                    "handle": 2,
                    "batch_capacity": 1,
                    "token_capacity": 2048,
                    "output_bindings": [
                        {"buffer_name": "rgb_landscape", "rank_zero_only": true}
                    ]
                }
            ]
        });
        let exec = super::execution(&exec_json, &[alloc.clone()]).unwrap();
        assert_eq!(exec.graphs[0].output_bindings.len(), 1);
        assert_eq!(exec.graphs[0].output_bindings[0].buffer_name, "audio_pcm");
        assert!(exec.graphs[0].output_bindings[0].rank_zero_only);
        assert_eq!(exec.graphs[1].output_bindings.len(), 1);
        assert_eq!(exec.graphs[1].output_bindings[0].buffer_name, "rgb_landscape");
        assert!(exec.graphs[1].output_bindings[0].rank_zero_only);

        // Reject missing output_bindings on diffusion_decode, duplicate/reserved outputs, batch mismatch, and input collision.
        let mut bad_decode = exec_json.clone();
        bad_decode["graphs"][1]["output_bindings"] = serde_json::json!([]);
        assert!(super::execution(&bad_decode, &[alloc.clone()]).is_err());

        let mut dup_output = exec_json.clone();
        dup_output["graphs"][1]["output_bindings"] = serde_json::json!([
            {"buffer_name": "rgb_landscape", "rank_zero_only": true},
            {"buffer_name": "rgb_landscape", "rank_zero_only": false}
        ]);
        assert!(super::execution(&dup_output, &[alloc.clone()]).is_err());

        let mut reserved_output = exec_json.clone();
        reserved_output["graphs"][0]["output_bindings"] = serde_json::json!([
            {"buffer_name": "completion_records", "rank_zero_only": true}
        ]);
        assert!(super::execution(&reserved_output, &[alloc.clone()]).is_err());

        let mut wrong_batch = exec_json.clone();
        wrong_batch["graphs"][1]["batch_capacity"] = serde_json::json!(2);
        assert!(super::execution(&wrong_batch, &[alloc.clone()]).is_err());

        let mut input_collision = exec_json.clone();
        input_collision["graphs"][0]["input_bindings"] = serde_json::json!([
            {"buffer_name": "rgb_landscape", "host_offset": 0, "nbytes": rgb_bytes}
        ]);
        assert!(super::execution(&input_collision, &[alloc]).is_err());
    }

    #[test]
    fn publish_payload_round_trips_diffusion_core_without_sampling_defaults() {
        use prost::Message;
        let root = tempfile::tempdir().unwrap();
        let stage = root.path().join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        let tok_path = root.path().join("tokenizer.json");
        std::fs::write(&tok_path, b"{}").unwrap();
        let weight = vec![0xABu8; 256];
        let weight_path = stage.join("storage-0.bin");
        std::fs::write(&weight_path, &weight).unwrap();
        let cubin = vec![0xCDu8; 64];
        let cubin_path = stage.join("cubin.bin");
        std::fs::write(&cubin_path, &cubin).unwrap();
        let graph = vec![0xEFu8; 32];
        let graph_path = stage.join("graph.bin");
        std::fs::write(&graph_path, &graph).unwrap();

        let mut index = super::super::wire::ModelIndex {
            version: 5,
            ranks: vec![super::super::wire::BundleIndex {
                architecture: vec![12, 0],
                allocations: vec![super::super::wire::Allocation {
                    name: "device-0".into(),
                    nbytes: weight.len() as u64,
                    alignment: 256,
                    data_spans: vec![super::super::wire::Span {
                        offset: 0,
                        nbytes: weight.len() as u64,
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                modules: vec![super::super::wire::Module {
                    name: "m0".into(),
                    file: "m0.cubin".into(),
                    globals: vec![],
                }],
                graphs: vec![super::super::wire::GraphIndex {
                    name: "decode_b1_64x64".into(),
                    resource: "decode_b1_64x64.graph".into(),
                    node_count: 1,
                    ..Default::default()
                }],
                execution: Some(super::super::wire::Execution {
                    abi_version: 6,
                    max_active: 1,
                    input_frame_bytes: 64,
                    graphs: vec![super::super::wire::ExecutionGraph {
                        name: "decode_b1_64x64".into(),
                        kind: "diffusion_decode".into(),
                        batch_capacity: 1,
                        token_capacity: 16,
                        output_bindings: vec![super::super::wire::OutputReadback {
                            buffer_name: "rgb_output".into(),
                            rank_zero_only: true,
                        }],
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                context: Some(super::super::wire::Context::default()),
                resources: [
                    (
                        "m0.cubin".into(),
                        super::super::wire::Span {
                            offset: weight.len() as u64,
                            nbytes: cubin.len() as u64,
                            ..Default::default()
                        },
                    ),
                    (
                        "decode_b1_64x64.graph".into(),
                        super::super::wire::Span {
                            offset: (weight.len() + cubin.len()) as u64,
                            nbytes: graph.len() as u64,
                            ..Default::default()
                        },
                    ),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let server = serde_json::json!({
            "model_id": "test/diffusion-payload",
            "identity": "0000000000000000000000000000000000000000000000000000000000000000",
            "max_sequence_tokens": 128,
            "prefill_chunk_size": 0,
            "pages": 0,
            "state_rows": 2,
            "snapshots": 0,
            "page_tokens": 0,
            "assets": {"tokenizer": {"path": tok_path}},
            "frontend": {
                "tokenizer": {},
                "prompt_encoder": "PROMPT_RAW_TEXT",
                "eos_token_ids": []
            },
            "model_contract": {
                "version": 3,
                "vocabulary": 0,
                "input_vocabulary": 1000,
                "cache": {"page_tokens": 0, "regions": [], "page_tables": []},
                "frontend": {"assistant_marker": ""},
                "iteration_bounds": {
                    "default_steps": 8,
                    "min_steps": 1,
                    "max_steps": 16
                },
                "graphs": [{
                    "graph": "decode_b1_64x64",
                    "kind": "DIFFUSION_DECODE",
                    "outputs": [{
                        "buffer": "rgb_output",
                        "kind": "IMAGE_RGB_U8",
                        "rate_hz": 0,
                        "default_variant": true
                    }],
                    "state_rows_per_request": 1
                }]
            }
        });
        let assets = super::serving_metadata(&mut index, &server).unwrap();
        let (tok_staged, tok_len, tok_sha) =
            super::write_asset(&stage, "tokenizer", &assets["tokenizer"], 1).unwrap();
        let tok_offset = 4096u64;
        index.assets.push(super::super::wire::Asset {
            name: "tokenizer".into(),
            sha256: tok_sha,
            payload: Some(super::super::wire::Span {
                offset: tok_offset,
                nbytes: tok_len,
                ..Default::default()
            }),
        });
        let rank = super::super::RankOutput {
            index,
            payload: vec![
                super::super::FilePart {
                    offset: 0,
                    source: super::super::FileSource {
                        path: weight_path,
                        offset: 0,
                        nbytes: weight.len() as u64,
                    },
                },
                super::super::FilePart {
                    offset: weight.len() as u64,
                    source: super::super::FileSource {
                        path: cubin_path,
                        offset: 0,
                        nbytes: cubin.len() as u64,
                    },
                },
                super::super::FilePart {
                    offset: (weight.len() + cubin.len()) as u64,
                    source: super::super::FileSource {
                        path: graph_path,
                        offset: 0,
                        nbytes: graph.len() as u64,
                    },
                },
                super::super::FilePart {
                    offset: tok_offset,
                    source: super::super::FileSource {
                        path: tok_staged,
                        offset: 0,
                        nbytes: tok_len,
                    },
                },
            ],
            staging: Some(stage),
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            weight_payload: None,
            external_extents: vec![],
            strided_initializers: vec![],
            deployment_id: None,
            hardware: None,
            payload_leases: Default::default(),
        };
        let publisher = super::super::protection::Publisher::from_seed(
            &[7u8; 32],
            "local-development".into(),
            "local-development".into(),
            true,
            None,
        )
        .unwrap();
        let destination = root.path().join("out-core");
        super::super::core::publish_payload(
            &destination,
            &[rank],
            vec![],
            None,
            &publisher,
            None,
            false,
            "directory",
        )
        .unwrap();
        let metadata = helios_core::core::reader::Metadata::open(&destination).unwrap();
        let envelope = helios_core::core::protection::envelope(&metadata.envelope).unwrap();
        let core_body =
            helios_core::core::schema::wire::CoreBody::decode(envelope.core_body.as_slice())
                .unwrap();
        assert!(core_body.sampling_defaults.is_none());
        assert_eq!(core_body.assets.len(), 1);
        assert_eq!(core_body.assets[0].name, "tokenizer");
        assert_eq!(
            core_body.frontend.as_ref().unwrap().prompt_encoder,
            super::super::wire::PromptEncoder::PromptRawText as i32
        );
        let dep_body = helios_core::core::schema::wire::DeploymentBody::decode(
            envelope.deployments[0].body.as_slice(),
        )
        .unwrap();
        let serving = dep_body.contract.as_ref().unwrap();
        assert!(serving.speculative_proposal_source.is_empty());
        let model = serving.model_contract.as_ref().unwrap();
        let bounds = model.iteration_bounds.as_ref().unwrap();
        assert_eq!((bounds.default_steps, bounds.min_steps, bounds.max_steps), (8, 1, 16));
        assert_eq!(model.graphs[0].outputs[0].buffer, "rgb_output");
        assert_eq!(
            model.graphs[0].outputs[0].kind,
            super::super::wire::OutputKind::ImageRgbU8 as i32
        );
        let rank_body = helios_core::core::schema::wire::RankBody::decode(
            envelope.ranks[0].body.as_slice(),
        )
        .unwrap();
        let decode_graph = &rank_body.execution.as_ref().unwrap().graphs[0];
        assert_eq!(decode_graph.output_bindings.len(), 1);
        assert_eq!(decode_graph.output_bindings[0].buffer_name, "rgb_output");
        assert!(decode_graph.output_bindings[0].rank_zero_only);
    }
}

#[pyclass(frozen, module = "flare_heliopause")]
pub(crate) struct NativeRankOutput {
    pub(crate) output: super::RankOutput,
}

#[pymethods]
impl NativeRankOutput {
    #[staticmethod]
    fn from_sources(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let output = py
            .detach(|| super::core::read_sources(&path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { output })
    }
    fn summary(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(||->super::Result<String>{
            let bundle=self.output.index.ranks.first().ok_or_else(||super::invalid("rank output lacks resource bundle"))?;
            let cubin_bytes=bundle.modules.iter().try_fold(0u64,|size,module|->super::Result<_>{
                let bytes=bundle.resources.get(&module.file).ok_or_else(||super::invalid("module resource is absent"))?.nbytes;
                size.checked_add(bytes).ok_or_else(||super::invalid("module byte count overflow"))
            })?;
            Ok(serde_json::to_string(&serde_json::json!({"allocations":self.output.allocations,
                "module_globals":self.output.module_globals,"external":self.output.external,
                "export_counts":{"kernels":bundle.functions.len(),"modules":bundle.modules.len(),"cubin_bytes":cubin_bytes}}))?)
        }).map_err(|e|PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn export_reset_peer_storage(
    py: Python<'_>,
    context: usize,
    ranges: Vec<(u64, u64)>,
    owners: Py<PyAny>,
) -> PyResult<()> {
    if owners.bind(py).is_none() {
        return Err(PyValueError::new_err(
            "collective reset requires retained preparation storage",
        ));
    }
    let mut lease = OwnerLease(Some(owners));
    let (result, drain) = py.detach(|| {
        (
            super::capture::reset_peer_storage(context, &ranges),
            super::capture::drain_context(context),
        )
    });
    if drain.is_ok() {
        drop(lease.take_after_drain());
    }
    if let Err(error) = drain {
        let primary = result
            .as_ref()
            .err()
            .map(|e| format!("{e}; "))
            .unwrap_or_default();
        return Err(PyRuntimeError::new_err(format!(
            "{primary}collective reset CUDA drain failed; preparation owners retained: {error}"
        )));
    }
    result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}
