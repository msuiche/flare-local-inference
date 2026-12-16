/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic persistent-worker CUDA Green Context partition and lifecycle controller.

use std::ffi::{c_int, c_uint};
use std::num::NonZeroU32;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

pub use crate::execution::WorkerState;
use crate::execution::{PersistentWorkerControl, PersistentWorkerSnapshot};

use super::driver::{
    CU_DEV_RESOURCE_TYPE_INVALID, CU_DEV_RESOURCE_TYPE_SM, CU_DEV_SM_RESOURCE_GROUP_BACKFILL,
    CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, CU_GREEN_CTX_DEFAULT_STREAM,
    CU_STREAM_NON_BLOCKING, CUDA_ERROR_NOT_READY, DevResource, DevSmResource,
    DevSmResourceGroupParams, Driver, Handle,
};
use super::format::invalid;
use crate::{Error, ExecutionError, Result};

/// Actionable CLI hint appended when GPU prefix-cache compression cannot form a Green Context partition.
pub(super) const CPU_CODEC_HINT: &str = "; use --lossless-kv-compression cpu";

/// Requested SM partition topology for [`GreenContextPartition::create`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PartitionRequest {
    /// Two-way `(worker, compute)` split for a persistent worker without GPU codec isolation.
    Worker(NonZeroU32),
    /// Two-way `(codec, compute)` split for GPU prefix-cache compression without a worker.
    Codec,
    /// Three-way `(worker, codec, compute)` split for a persistent worker with GPU compression.
    WorkerAndCodec(NonZeroU32),
}

impl PartitionRequest {
    pub(super) fn from_options(
        worker_sm_count: Option<u32>,
        reserve_codec_partition: bool,
    ) -> Result<Option<Self>> {
        match (worker_sm_count, reserve_codec_partition) {
            (None, false) => Ok(None),
            (Some(0), _) => Err(invalid(
                "persistent worker requires a positive worker_sm_count",
            )),
            (Some(count), false) => Ok(Some(Self::Worker(NonZeroU32::new(count).unwrap()))),
            (None, true) => Ok(Some(Self::Codec)),
            (Some(count), true) => Ok(Some(Self::WorkerAndCodec(NonZeroU32::new(count).unwrap()))),
        }
    }

    pub(super) fn worker_sms(self) -> Option<u32> {
        match self {
            Self::Worker(count) | Self::WorkerAndCodec(count) => Some(count.get()),
            Self::Codec => None,
        }
    }

    pub(super) fn reserves_codec(self) -> bool {
        matches!(self, Self::Codec | Self::WorkerAndCodec(_))
    }

    pub(super) fn cpu_codec_hint(self) -> &'static str {
        if self.reserves_codec() {
            CPU_CODEC_HINT
        } else {
            ""
        }
    }
}

/// Maximum time `PersistentWorkerRuntime::stop` polls `cuStreamQuery` after setting `stop_flag`.
const WORKER_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const WORKER_DRAIN_SPIN_POLLS: u32 = 64;
const WORKER_DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(1);
/// Non-portable CTA cluster width (16 CTAs) requested for the compute green context when the
/// device reports at least 8-SM co-scheduling alignment and at least 16 remaining compute SMs.
const PREFERRED_COMPUTE_COSCHEDULED_SMS: u32 = 16;

/// Partitioned CUDA Green Contexts and non-blocking streams for SM-isolated execution.
///
/// Supports three partition topologies:
/// - 2-way `(worker, compute)` for persistent-worker cores without GPU KV compression,
/// - 2-way `(codec, compute)` for non-worker cores with GPU KV compression,
/// - 3-way `(worker, codec, compute)` for persistent-worker cores with GPU KV compression.
pub(super) struct GreenContextPartition {
    pub(super) worker_green_ctx: Handle,
    pub(super) codec_green_ctx: Handle,
    pub(super) compute_green_ctx: Handle,
    pub(super) worker_context: Handle,
    pub(super) codec_context: Handle,
    pub(super) compute_context: Handle,
    pub(super) worker_stream: Handle,
    pub(super) compute_stream: Handle,
    pub(super) worker_sm_count: u32,
    pub(super) codec_sm_count: u32,
    pub(super) compute_sm_count: u32,
    pub(super) compute_coscheduled_alignment: u32,
    /// True when created via CUDA 13.1+ `cuDevSmResourceSplit` (where
    /// `compute_coscheduled_alignment` reflects the requested `coscheduled_sm_count`),
    /// false when created via CUDA 13.0 `cuDevSmResourceSplitByCount` (where
    /// `cuGreenCtxGetDevResource` may report TPC re-split granularity rather than max cluster size).
    pub(super) structured_split: bool,
}

// SAFETY: CUDA green contexts and streams may be transferred across threads while owned by
// `NativeResources`, which serializes creation and teardown.
unsafe impl Send for GreenContextPartition {}

/// Planned SM partition parameters for the optional worker, optional GPU codec, and compute groups.
struct SmSplitPlan {
    request: PartitionRequest,
    primary: Vec<DevSmResourceGroupParams>,
    fallback: Option<Vec<DevSmResourceGroupParams>>,
    worker_index: Option<usize>,
    codec_index: Option<usize>,
    compute_index: usize,
    aligned_worker_sms: Option<u32>,
    aligned_codec_sms: Option<u32>,
    baseline_coscheduled: u32,
    min_compute_coscheduled: u32,
    min_compute_sms: u32,
    max_cluster_size: u32,
    required_compute_sms: u32,
}

/// Plan two or three structured SM resource groups for `cuDevSmResourceSplit` (or the CUDA 13.0
/// `cuDevSmResourceSplitByCount` fallback):
/// - when `request` includes a persistent worker, a worker group receives its requested SM count
///   rounded up to the device's co-scheduled SM alignment;
/// - when `request` reserves GPU KV-codec execution, a codec group receives one minimal aligned SM
///   partition so codec kernels never contend with cooperative compute SMs;
/// - the final compute group uses discovery mode (`sm_count = 0`) with
///   `CU_DEV_SM_RESOURCE_GROUP_BACKFILL` to claim all remaining SMs while preserving co-scheduled
///   SM alignment for multi-CTA clusters and meeting any declared `min_compute_sms` / `max_cluster_size`
///   bounds.
///
/// When `max_cluster_size` does not already force a wider alignment, the device reports at least
/// 8-SM co-scheduled alignment, and at least 16 compute SMs remain, `primary` requests
/// `coscheduled_sm_count = 16` on the compute group with `fallback` retrying at the baseline
/// alignment if the driver rejects 16.
fn plan_sm_split(
    device_sm: DevSmResource,
    request: PartitionRequest,
    min_compute_sms: u32,
    max_cluster_size: u32,
) -> Result<SmSplitPlan> {
    let total_sms = device_sm.sm_count;
    if total_sms == 0 {
        return Err(invalid("device reported zero streaming multiprocessors"));
    }
    let coscheduled = device_sm.sm_coscheduled_alignment.max(2);
    let min_partition = device_sm.min_sm_partition_size.max(coscheduled);
    let required_compute_coscheduled = if max_cluster_size > coscheduled {
        max_cluster_size
            .checked_next_multiple_of(coscheduled)
            .ok_or_else(|| invalid("graph max_cluster_size overflows co-scheduled SM alignment"))?
    } else {
        coscheduled
    };
    let aligned_worker = request
        .worker_sms()
        .map(|requested| {
            requested
                .max(min_partition)
                .checked_next_multiple_of(coscheduled)
                .ok_or_else(|| invalid("persistent worker SM request overflows alignment"))
        })
        .transpose()?;
    let aligned_codec = request
        .reserves_codec()
        .then(|| {
            min_partition
                .checked_next_multiple_of(coscheduled)
                .ok_or_else(|| invalid("GPU codec SM partition overflows alignment"))
        })
        .transpose()?;
    let reserved_sms = aligned_worker
        .unwrap_or(0)
        .checked_add(aligned_codec.unwrap_or(0))
        .ok_or_else(|| invalid("green context SM reservation overflows alignment"))?;
    let required_compute_sms = min_partition
        .max(min_compute_sms)
        .max(required_compute_coscheduled);
    if reserved_sms >= total_sms || total_sms - reserved_sms < required_compute_sms {
        let remaining = total_sms.saturating_sub(reserved_sms);
        let requirement_detail = if min_compute_sms > min_partition || max_cluster_size > coscheduled {
            format!(
                " (remaining {remaining} SMs < required {required_compute_sms} SMs for min_compute_sms={min_compute_sms}, max_cluster_size={max_cluster_size})"
            )
        } else {
            String::new()
        };
        let message = match request {
            PartitionRequest::WorkerAndCodec(_) => format!(
                "persistent worker ({} SMs) and GPU codec partition ({} SMs) at co-scheduled alignment {coscheduled} out of {total_sms} leave insufficient structured compute SMs{requirement_detail} for GPU checkpoint compression{CPU_CODEC_HINT}",
                aligned_worker.unwrap(),
                aligned_codec.unwrap(),
            ),
            PartitionRequest::Codec => format!(
                "GPU codec partition ({} SMs) at co-scheduled alignment {coscheduled} out of {total_sms} leaves insufficient structured compute SMs{requirement_detail} for GPU checkpoint compression{CPU_CODEC_HINT}",
                aligned_codec.unwrap(),
            ),
            PartitionRequest::Worker(requested) => format!(
                "persistent worker requested {requested} SMs (aligned to {} at co-scheduled alignment {coscheduled}) out of {total_sms}, leaving insufficient structured compute SMs{requirement_detail}",
                aligned_worker.unwrap(),
            ),
        };
        return Err(invalid(message));
    }
    let group_capacity =
        usize::from(aligned_worker.is_some()) + usize::from(aligned_codec.is_some()) + 1;
    let mut base_params = Vec::with_capacity(group_capacity);
    let worker_index = aligned_worker.map(|worker_sms| {
        let idx = base_params.len();
        base_params.push(DevSmResourceGroupParams {
            sm_count: worker_sms,
            coscheduled_sm_count: coscheduled,
            preferred_coscheduled_sm_count: 0,
            flags: 0,
            reserved: [0; 12],
        });
        idx
    });
    let codec_index = aligned_codec.map(|codec_sms| {
        let idx = base_params.len();
        base_params.push(DevSmResourceGroupParams {
            sm_count: codec_sms,
            coscheduled_sm_count: coscheduled,
            preferred_coscheduled_sm_count: 0,
            flags: 0,
            reserved: [0; 12],
        });
        idx
    });
    let compute_index = base_params.len();
    base_params.push(DevSmResourceGroupParams {
        sm_count: 0,
        coscheduled_sm_count: required_compute_coscheduled,
        preferred_coscheduled_sm_count: 0,
        flags: CU_DEV_SM_RESOURCE_GROUP_BACKFILL,
        reserved: [0; 12],
    });
    let remaining_sms = total_sms - reserved_sms;
    let (primary, fallback) = if coscheduled >= 8
        && required_compute_coscheduled < PREFERRED_COMPUTE_COSCHEDULED_SMS
        && remaining_sms >= PREFERRED_COMPUTE_COSCHEDULED_SMS
    {
        let mut preferred = base_params.clone();
        preferred[compute_index].coscheduled_sm_count = PREFERRED_COMPUTE_COSCHEDULED_SMS;
        (preferred, Some(base_params))
    } else {
        (base_params, None)
    };
    Ok(SmSplitPlan {
        request,
        primary,
        fallback,
        worker_index,
        codec_index,
        compute_index,
        aligned_worker_sms: aligned_worker,
        aligned_codec_sms: aligned_codec,
        baseline_coscheduled: coscheduled,
        min_compute_coscheduled: required_compute_coscheduled,
        min_compute_sms,
        max_cluster_size,
        required_compute_sms,
    })
}

/// Plan the structured compute SM target and flag attempts for the CUDA 13.0
/// `cuDevSmResourceSplitByCount` fallback.
///
/// Compute is placed in `result[0]` (the structured output) rather than `remainder` so compute
/// retains hardware co-scheduled SM alignment while worker/codec claim the disjoint remainder.
fn plan_split_by_count(
    device_sm: DevSmResource,
    plan: &SmSplitPlan,
) -> Result<(u32, u32, &'static [c_uint])> {
    let reserved_sms = plan
        .aligned_worker_sms
        .unwrap_or(0)
        .saturating_add(plan.aligned_codec_sms.unwrap_or(0));
    let remaining_sms = device_sm.sm_count.saturating_sub(reserved_sms);
    let compute_target = (remaining_sms / plan.baseline_coscheduled) * plan.baseline_coscheduled;
    if compute_target < plan.required_compute_sms {
        let suffix = plan.request.cpu_codec_hint();
        return Err(invalid(format!(
            "cuDevSmResourceSplitByCount aligned compute partition ({compute_target} SMs out of {}) is below required {} SMs{suffix}",
            device_sm.sm_count, plan.required_compute_sms
        )));
    }
    let flags: &'static [c_uint] = if plan.min_compute_coscheduled > plan.baseline_coscheduled {
        &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE]
    } else if plan.fallback.is_some() {
        &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 0]
    } else {
        &[0]
    };
    Ok((compute_target, reserved_sms, flags))
}

/// Validate structured `cuDevSmResourceSplit` output groups against the planned worker, codec,
/// compute SM floor, cluster SM bound, and co-scheduled alignment requirements.
fn validate_structured_split_groups(
    plan: &SmSplitPlan,
    device_sm_info: DevSmResource,
    groups: &[DevResource],
    group_params: &[DevSmResourceGroupParams],
) -> Result<(Option<DevResource>, Option<DevResource>, DevResource)> {
    let suffix = plan.request.cpu_codec_hint();
    if let Some(idx) = plan.worker_index {
        let worker_split = groups[idx]
            .sm()
            .ok_or_else(|| invalid("worker SM split did not return an SM resource"))?;
        if worker_split.sm_count < group_params[idx].sm_count {
            return Err(invalid(format!(
                "SM split for persistent worker ({} requested out of {}) returned {} SMs",
                group_params[idx].sm_count, device_sm_info.sm_count, worker_split.sm_count
            )));
        }
    }
    if let Some(idx) = plan.codec_index {
        let codec_split = groups[idx]
            .sm()
            .ok_or_else(|| invalid("codec SM split did not return an SM resource"))?;
        if codec_split.sm_count < group_params[idx].sm_count {
            return Err(invalid(format!(
                "SM split for GPU codec ({} requested out of {}) returned {} SMs{suffix}",
                group_params[idx].sm_count, device_sm_info.sm_count, codec_split.sm_count
            )));
        }
    }
    let compute_split = groups[plan.compute_index]
        .sm()
        .ok_or_else(|| invalid("compute SM split did not return an SM resource"))?;
    validate_compute_sm_and_cluster_floor(
        compute_split.sm_count,
        Some(device_sm_info.sm_count),
        plan.min_compute_sms,
        plan.max_cluster_size,
        suffix,
    )?;
    if compute_split.sm_coscheduled_alignment < plan.min_compute_coscheduled {
        return Err(invalid(format!(
            "compute SM partition co-scheduled alignment {} is below required {}{suffix}",
            compute_split.sm_coscheduled_alignment, plan.min_compute_coscheduled
        )));
    }
    Ok((
        plan.worker_index.map(|idx| groups[idx]),
        plan.codec_index.map(|idx| groups[idx]),
        groups[plan.compute_index],
    ))
}

fn validate_compute_sm_and_cluster_floor(
    sm_count: u32,
    total_device_sms: Option<u32>,
    min_compute_sms: u32,
    max_cluster_size: u32,
    suffix: &str,
) -> Result<()> {
    let required_min = min_compute_sms.max(1);
    if sm_count < required_min {
        return Err(match total_device_sms {
            Some(total) => invalid(format!(
                "SM split left {sm_count} compute SMs out of {total}, below required minimum {required_min}{suffix}"
            )),
            None => invalid(format!(
                "compute green context partition has {sm_count} SMs, below required minimum {required_min}{suffix}"
            )),
        });
    }
    if max_cluster_size > sm_count {
        return Err(match total_device_sms {
            Some(total) => invalid(format!(
                "SM split left {sm_count} compute SMs out of {total}, below required cluster size {max_cluster_size}{suffix}"
            )),
            None => invalid(format!(
                "compute green context partition has {sm_count} SMs, below required cluster size {max_cluster_size}{suffix}"
            )),
        });
    }
    Ok(())
}

enum CountSplitError {
    Geometry(Error),
    NonGeometry(Error),
}

/// Select `(compute_out, remainder_out)` from `cuDevSmResourceSplitByCount`.
///
/// Always prefers the maximal aligned `compute_target` across `flag_attempts` without sacrificing
/// compute SMs when a valid split succeeds at `compute_target`. Only when `plan.max_cluster_size > 1`
/// and every flag attempt at `compute_target` fails due to a geometry or remainder shortfall (for
/// example, `MAX_POTENTIAL_CLUSTER_SIZE` rounding `compute_target` upward to the full device and
/// leaving insufficient remainder SMs) does this probe a single bounded step-down
/// (`compute_target - baseline_coscheduled`), validating returned `compute_sm.sm_count` against
/// `min_compute_sms` and `max_cluster_size` so upward CUDA rounding (such as requesting 32 and
/// receiving 36) remains eligible without unbounded SM loss.
fn choose_split_by_count(
    device_sm_info: DevSmResource,
    plan: &SmSplitPlan,
    compute_target: u32,
    reserved_sms: u32,
    flag_attempts: &[c_uint],
    mut invoke: impl FnMut(
        c_uint,
        u32,
    )
        -> std::result::Result<(c_uint, DevResource, DevResource), (c_int, Error)>,
) -> Result<(DevResource, DevResource)> {
    let suffix = plan.request.cpu_codec_hint();

    let mut try_target =
        |target: u32| -> std::result::Result<(DevResource, DevResource), CountSplitError> {
            let mut geometry_error: Option<Error> = None;
            let mut non_geometry_error: Option<Error> = None;
            for &flags in flag_attempts {
                let (nb_groups, compute_out, remainder_out) = match invoke(flags, target) {
                    Ok(out) => out,
                    Err((status, err)) => {
                        if matches!(
                            status,
                            super::driver::CUDA_ERROR_INVALID_VALUE
                                | super::driver::CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION
                        ) {
                            geometry_error.get_or_insert(err);
                        } else {
                            non_geometry_error.get_or_insert(err);
                        }
                        continue;
                    }
                };
                if nb_groups == 0 {
                    geometry_error.get_or_insert_with(|| {
                        invalid(format!(
                            "cuDevSmResourceSplitByCount returned 0 compute groups (expected 1){suffix}"
                        ))
                    });
                    continue;
                }
                if nb_groups != 1 {
                    non_geometry_error.get_or_insert_with(|| {
                        invalid(format!(
                            "cuDevSmResourceSplitByCount returned {nb_groups} compute groups (expected 1){suffix}"
                        ))
                    });
                    continue;
                }
                let Some(compute_sm) = compute_out.sm() else {
                    non_geometry_error.get_or_insert_with(|| {
                        invalid(format!(
                            "compute SM split did not return an SM resource{suffix}"
                        ))
                    });
                    continue;
                };
                let rem_sm_count = if let Some(rem_sm) = remainder_out.sm() {
                    rem_sm.sm_count
                } else if remainder_out.kind == CU_DEV_RESOURCE_TYPE_INVALID && reserved_sms > 0 {
                    // Per CUDA's cuDevSmResourceSplitByCount contract, consuming all input SMs
                    // writes CU_DEV_RESOURCE_TYPE_INVALID (0) into `remaining`; treat that as
                    // zero remaining SMs so geometry/remainder shortfalls still reach Pass-2
                    // bounded step-down.
                    0
                } else {
                    non_geometry_error.get_or_insert_with(|| {
                        invalid(format!(
                            "SM split remainder did not return an SM resource{suffix}"
                        ))
                    });
                    continue;
                };
                if let Err(err) = validate_compute_sm_and_cluster_floor(
                    compute_sm.sm_count,
                    Some(device_sm_info.sm_count),
                    plan.min_compute_sms,
                    plan.max_cluster_size,
                    suffix,
                ) {
                    geometry_error.get_or_insert(err);
                    continue;
                }
                if rem_sm_count < reserved_sms {
                    geometry_error.get_or_insert_with(|| {
                        invalid(format!(
                            "SM split remainder ({rem_sm_count} SMs) is below reserved {reserved_sms} SMs{suffix}"
                        ))
                    });
                    continue;
                }
                return Ok((compute_out, remainder_out));
            }
            if let Some(err) = non_geometry_error {
                return Err(CountSplitError::NonGeometry(err));
            }
            Err(match geometry_error {
                Some(err) => CountSplitError::Geometry(err),
                None => CountSplitError::NonGeometry(invalid(format!(
                    "cuDevSmResourceSplitByCount could not partition SMs{suffix}"
                ))),
            })
        };

    // Pass 1: try the maximal aligned compute target first.
    let primary_error = match try_target(compute_target) {
        Ok(split) => return Ok(split),
        Err(CountSplitError::NonGeometry(err)) => return Err(err),
        Err(CountSplitError::Geometry(err)) => err,
    };

    // Pass 2: for clustered cores only, if the maximal target failed across all flag attempts due
    // to a geometry/remainder shortfall, probe one bounded step-down
    // (`compute_target - baseline_coscheduled`) so upward driver rounding under
    // `MAX_POTENTIAL_CLUSTER_SIZE` can still leave the reserved remainder without silently
    // shedding arbitrary compute SMs. Preserve `primary_error` if the retry also fails.
    if plan.max_cluster_size > 1
        && let Some(stepped_target) = compute_target.checked_sub(plan.baseline_coscheduled)
        && stepped_target > 0
        && let Ok(split) = try_target(stepped_target)
    {
        return Ok(split);
    }

    Err(primary_error)
}

/// Validate the actual SM geometry reported by `cuGreenCtxGetDevResource` for the compute
/// green context without inflating or overriding driver-reported alignment.
///
/// For structured splits (`cuDevSmResourceSplit`, CUDA 13.1+), `sm_coscheduled_alignment` is
/// enforced strictly against `required_compute_coscheduled`. For count-based splits
/// (`cuDevSmResourceSplitByCount`, CUDA 13.0 / R580), `cuGreenCtxGetDevResource` can report
/// TPC re-split granularity (such as `2` on GB10), which does not by itself establish the green
/// context's maximum launchable cluster limit. This validates non-zero alignment and
/// `sm_count >= max_cluster_size` and defers cluster-width validation to fail-closed per-kernel
/// `cuOccupancyMaxPotentialClusterSize` and
/// `cuOccupancyMaxActiveClusters` checks in `prepare_graphs`.
pub(super) fn validate_actual_compute_partition(
    actual_compute_sm: DevSmResource,
    required_min_compute_sms: u32,
    required_compute_coscheduled: u32,
    max_cluster_size: u32,
    structured_split: bool,
    request: PartitionRequest,
) -> Result<()> {
    let suffix = request.cpu_codec_hint();
    validate_compute_sm_and_cluster_floor(
        actual_compute_sm.sm_count,
        None,
        required_min_compute_sms,
        max_cluster_size,
        suffix,
    )?;
    if structured_split {
        if actual_compute_sm.sm_coscheduled_alignment < required_compute_coscheduled {
            return Err(invalid(format!(
                "compute green context partition returned co-scheduled alignment {}, below required {required_compute_coscheduled}{suffix}",
                actual_compute_sm.sm_coscheduled_alignment
            )));
        }
    } else if actual_compute_sm.sm_coscheduled_alignment == 0 {
        return Err(invalid(format!(
            "compute green context partition returned zero co-scheduled alignment{suffix}"
        )));
    }
    Ok(())
}

/// Invoke `cuDevSmResourceSplit` with the primary split plan and retry with the baseline-aligned
/// fallback if the driver rejects the wider compute co-scheduled alignment.
fn split_sm_groups(
    plan: &SmSplitPlan,
    mut invoke: impl FnMut(&mut [DevSmResourceGroupParams]) -> c_int,
) -> (c_int, Vec<DevSmResourceGroupParams>) {
    let mut active = plan.primary.clone();
    let status = invoke(&mut active);
    if status != 0 {
        if let Some(mut fallback) = plan.fallback.clone() {
            let fallback_status = invoke(&mut fallback);
            return (fallback_status, fallback);
        }
    }
    (status, active)
}

#[cfg(test)]
fn preflight_structured_split(
    device_sm_info: DevSmResource,
    request: PartitionRequest,
    min_compute_sms: u32,
    max_cluster_size: u32,
    mut invoke_split: impl FnMut(&mut [DevResource], &mut [DevSmResourceGroupParams]) -> c_int,
    mut check_status: impl FnMut(c_int) -> Result<()>,
) -> Result<()> {
    let plan = plan_sm_split(device_sm_info, request, min_compute_sms, max_cluster_size)?;
    let group_count = plan.primary.len();
    let mut groups = vec![DevResource::zeroed(); group_count];
    let (status, group_params) = split_sm_groups(&plan, |params| {
        groups.fill(DevResource::zeroed());
        invoke_split(&mut groups, params)
    });
    check_status(status)?;
    let _ = validate_structured_split_groups(&plan, device_sm_info, &groups, &group_params)?;
    Ok(())
}

#[cfg(test)]
pub(super) fn preflight_count_split(
    device_sm_info: DevSmResource,
    request: PartitionRequest,
    min_compute_sms: u32,
    max_cluster_size: u32,
    invoke_split: impl FnMut(
        c_uint,
        u32,
    )
        -> std::result::Result<(c_uint, DevResource, DevResource), (c_int, Error)>,
) -> Result<()> {
    let plan = plan_sm_split(device_sm_info, request, min_compute_sms, max_cluster_size)?;
    let (compute_target, reserved_sms, flag_attempts) = plan_split_by_count(device_sm_info, &plan)?;
    let _ = choose_split_by_count(
        device_sm_info,
        &plan,
        compute_target,
        reserved_sms,
        flag_attempts,
        invoke_split,
    )?;
    Ok(())
}

fn require_green_ctx(
    driver: &Driver,
    request: PartitionRequest,
) -> Result<&super::driver::GreenCtxDriver> {
    driver.green_ctx.as_ref().ok_or_else(|| {
        if request.worker_sms().is_some() {
            invalid("persistent worker requires CUDA driver Green Context APIs")
        } else {
            invalid(format!(
                "GPU prefix-cache compression requires CUDA driver Green Context APIs{CPU_CODEC_HINT}"
            ))
        }
    })
}

type SplitByCountFn = unsafe extern "C" fn(
    *mut DevResource,
    *mut c_uint,
    *const DevResource,
    *mut DevResource,
    c_uint,
    u32,
) -> c_int;

enum InitialSmSplit {
    Structured {
        worker: Option<DevResource>,
        codec: Option<DevResource>,
        compute: DevResource,
    },
    Count {
        compute: DevResource,
        remainder: DevResource,
        split_by_count: SplitByCountFn,
    },
}

unsafe fn split_initial_sm_resources(
    driver: &Driver,
    gc: &super::driver::GreenCtxDriver,
    device: i32,
    request: PartitionRequest,
    min_compute_sms: u32,
    max_cluster_size: u32,
    prefer_structured_split: bool,
) -> Result<(DevSmResource, SmSplitPlan, InitialSmSplit)> {
    // SAFETY: Output structs satisfy cuda.h contracts; neither `cuDeviceGetDevResource` nor
    // SM resource split calls allocate GPU memory or create CUDA contexts.
    unsafe {
        let mut device_sm = DevResource::zeroed();
        driver.check(
            "cuDeviceGetDevResource(SM)",
            (gc.device_get_dev_resource)(device, &mut device_sm, CU_DEV_RESOURCE_TYPE_SM),
        )?;
        let device_sm_info = device_sm
            .sm()
            .ok_or_else(|| invalid("device did not report an SM resource"))?;
        let plan = plan_sm_split(device_sm_info, request, min_compute_sms, max_cluster_size)?;
        let suffix = request.cpu_codec_hint();
        if let Some(split_structured) = gc.dev_sm_resource_split.filter(|_| prefer_structured_split)
        {
            let group_count = plan.primary.len();
            let mut groups = vec![DevResource::zeroed(); group_count];
            let (status, group_params) = split_sm_groups(&plan, |params| {
                groups.fill(DevResource::zeroed());
                split_structured(
                    groups.as_mut_ptr(),
                    group_count as u32,
                    &device_sm,
                    null_mut(),
                    0,
                    params.as_mut_ptr(),
                )
            });
            driver.check("cuDevSmResourceSplit", status)?;
            let (worker, codec, compute) =
                validate_structured_split_groups(&plan, device_sm_info, &groups, &group_params)?;
            Ok((
                device_sm_info,
                plan,
                InitialSmSplit::Structured {
                    worker,
                    codec,
                    compute,
                },
            ))
        } else if let Some(split_by_count) = gc.dev_sm_resource_split_by_count {
            let (compute_target, reserved_sms, flag_attempts) =
                plan_split_by_count(device_sm_info, &plan)?;
            let (compute, remainder) = choose_split_by_count(
                device_sm_info,
                &plan,
                compute_target,
                reserved_sms,
                flag_attempts,
                |flags, target| {
                    let mut compute_out = DevResource::zeroed();
                    let mut remainder_out = DevResource::zeroed();
                    let mut nb_groups: c_uint = 1;
                    let status = split_by_count(
                        &mut compute_out,
                        &mut nb_groups,
                        &device_sm,
                        &mut remainder_out,
                        flags,
                        target,
                    );
                    if status != 0 {
                        let err = driver
                            .check("cuDevSmResourceSplitByCount(compute)", status)
                            .unwrap_err();
                        return Err((status, err));
                    }
                    Ok((nb_groups, compute_out, remainder_out))
                },
            )?;
            Ok((
                device_sm_info,
                plan,
                InitialSmSplit::Count {
                    compute,
                    remainder,
                    split_by_count,
                },
            ))
        } else {
            Err(invalid(format!(
                "CUDA driver exports neither cuDevSmResourceSplit nor cuDevSmResourceSplitByCount{suffix}"
            )))
        }
    }
}

impl GreenContextPartition {
    /// Preflight initial SM-partition feasibility against `cuDeviceGetDevResource` before model
    /// memory allocation and weight loading, without creating green contexts or reserving VA.
    ///
    /// On CUDA 13.1+ structured splits (`cuDevSmResourceSplit`), this validates the complete
    /// planned 2-way or 3-way SM split. On CUDA 13.0 count-based splits
    /// (`cuDevSmResourceSplitByCount`), this validates the initial compute/remainder split;
    /// created green-context geometry (`cuGreenCtxGetDevResource`), three-way remainder
    /// re-splitting through a temporary green context, and per-kernel cluster occupancy checks
    /// run after fixed-VA reservations in `prepare_kernels` and `prepare_graphs`.
    pub(super) unsafe fn preflight(
        driver: &Driver,
        device: i32,
        request: PartitionRequest,
        min_compute_sms: u32,
        max_cluster_size: u32,
    ) -> Result<()> {
        unsafe {
            Self::preflight_with_strategy(
                driver,
                device,
                request,
                min_compute_sms,
                max_cluster_size,
                true,
            )
        }
    }

    unsafe fn preflight_with_strategy(
        driver: &Driver,
        device: i32,
        request: PartitionRequest,
        min_compute_sms: u32,
        max_cluster_size: u32,
        prefer_structured_split: bool,
    ) -> Result<()> {
        let gc = require_green_ctx(driver, request)?;
        let _ = unsafe {
            split_initial_sm_resources(
                driver,
                gc,
                device,
                request,
                min_compute_sms,
                max_cluster_size,
                prefer_structured_split,
            )?
        };
        Ok(())
    }

    /// Split the device's SMs into disjoint partitions:
    /// an optional worker partition, an optional GPU codec partition, and a compute partition
    /// satisfying `min_compute_sms` and `max_cluster_size`.
    ///
    /// Uses `cuDevSmResourceSplit` on CUDA 13.1+ drivers and falls back to
    /// `cuDevSmResourceSplitByCount` on CUDA 13.0 / R580 drivers.
    pub(super) unsafe fn create(
        driver: &Driver,
        device: i32,
        request: PartitionRequest,
        min_compute_sms: u32,
        max_cluster_size: u32,
    ) -> Result<Self> {
        unsafe {
            Self::create_with_strategy(
                driver,
                device,
                request,
                min_compute_sms,
                max_cluster_size,
                true,
            )
        }
    }

    pub(super) unsafe fn create_with_strategy(
        driver: &Driver,
        device: i32,
        request: PartitionRequest,
        min_compute_sms: u32,
        max_cluster_size: u32,
        prefer_structured_split: bool,
    ) -> Result<Self> {
        let gc = require_green_ctx(driver, request)?;
        let mut partition = Self {
            worker_green_ctx: null_mut(),
            codec_green_ctx: null_mut(),
            compute_green_ctx: null_mut(),
            worker_context: null_mut(),
            codec_context: null_mut(),
            compute_context: null_mut(),
            worker_stream: null_mut(),
            compute_stream: null_mut(),
            worker_sm_count: 0,
            codec_sm_count: 0,
            compute_sm_count: 0,
            compute_coscheduled_alignment: 0,
            structured_split: false,
        };
        let mut temp_green_ctx: Handle = null_mut();
        let setup = (|| -> Result<()> {
            // SAFETY: Output structs and pointers satisfy cuda.h contracts; any handles created
            // before an error are released by `cleanup` below.
            unsafe {
                let (device_sm_info, plan, initial_split) = split_initial_sm_resources(
                    driver,
                    gc,
                    device,
                    request,
                    min_compute_sms,
                    max_cluster_size,
                    prefer_structured_split,
                )?;
                let suffix = request.cpu_codec_hint();
                let required_compute_coscheduled = plan.min_compute_coscheduled;
                let required_min_compute_sms = plan.min_compute_sms;
                let structured_split;
                let (mut worker_res, mut codec_res, mut compute_res): (
                    Option<DevResource>,
                    Option<DevResource>,
                    DevResource,
                ) = match initial_split {
                    InitialSmSplit::Structured {
                        worker,
                        codec,
                        compute,
                    } => {
                        structured_split = true;
                        (worker, codec, compute)
                    }
                    InitialSmSplit::Count {
                        compute: compute_out,
                        remainder: mut remainder_out,
                        split_by_count,
                    } => {
                        structured_split = false;
                        match request {
                            PartitionRequest::Worker(_) => (Some(remainder_out), None, compute_out),
                            PartitionRequest::Codec => (None, Some(remainder_out), compute_out),
                            PartitionRequest::WorkerAndCodec(_) => {
                                // Refresh remainder through a temporary green context because
                                // cuDevSmResourceSplitByCount outputs cannot be re-split directly.
                                let worker_sms = plan.aligned_worker_sms.unwrap();
                                let codec_sms = plan.aligned_codec_sms.unwrap();
                                let mut rem_desc = null_mut();
                                driver.check(
                                    "cuDevResourceGenerateDesc(remainder)",
                                    (gc.dev_resource_generate_desc)(
                                        &mut rem_desc,
                                        &mut remainder_out,
                                        1,
                                    ),
                                )?;
                                driver.check(
                                    "cuGreenCtxCreate(remainder)",
                                    (gc.green_ctx_create)(
                                        &mut temp_green_ctx,
                                        rem_desc,
                                        device,
                                        CU_GREEN_CTX_DEFAULT_STREAM,
                                    ),
                                )?;
                                let mut rem_actual = DevResource::zeroed();
                                driver.check(
                                    "cuGreenCtxGetDevResource(remainder)",
                                    (gc.green_ctx_get_dev_resource)(
                                        temp_green_ctx,
                                        &mut rem_actual,
                                        CU_DEV_RESOURCE_TYPE_SM,
                                    ),
                                )?;
                                let mut worker_out = DevResource::zeroed();
                                let mut codec_out = DevResource::zeroed();
                                let mut nb_worker: c_uint = 1;
                                driver.check(
                                    "cuDevSmResourceSplitByCount(worker)",
                                    split_by_count(
                                        &mut worker_out,
                                        &mut nb_worker,
                                        &rem_actual,
                                        &mut codec_out,
                                        0,
                                        worker_sms,
                                    ),
                                )?;
                                if nb_worker != 1 {
                                    return Err(invalid(format!(
                                        "cuDevSmResourceSplitByCount returned {nb_worker} worker groups (expected 1){suffix}"
                                    )));
                                }
                                let worker_sm = worker_out.sm().ok_or_else(|| {
                                    invalid("worker SM split did not return an SM resource")
                                })?;
                                if worker_sm.sm_count < worker_sms {
                                    return Err(invalid(format!(
                                        "SM split for persistent worker ({worker_sms} requested out of {}) returned {} SMs",
                                        device_sm_info.sm_count, worker_sm.sm_count
                                    )));
                                }
                                let codec_sm = codec_out.sm().ok_or_else(|| {
                                    invalid("codec SM split did not return an SM resource")
                                })?;
                                if codec_sm.sm_count < codec_sms {
                                    return Err(invalid(format!(
                                        "SM split for GPU codec ({codec_sms} requested out of {}) returned {} SMs{suffix}",
                                        device_sm_info.sm_count, codec_sm.sm_count
                                    )));
                                }
                                (Some(worker_out), Some(codec_out), compute_out)
                            }
                        }
                    }
                };

                let mut worker_desc = null_mut();
                if let Some(res) = worker_res.as_mut() {
                    driver.check(
                        "cuDevResourceGenerateDesc(worker)",
                        (gc.dev_resource_generate_desc)(&mut worker_desc, res, 1),
                    )?;
                }
                let mut codec_desc = null_mut();
                if let Some(res) = codec_res.as_mut() {
                    driver.check(
                        "cuDevResourceGenerateDesc(codec)",
                        (gc.dev_resource_generate_desc)(&mut codec_desc, res, 1),
                    )?;
                }
                let mut compute_desc = null_mut();
                driver.check(
                    "cuDevResourceGenerateDesc(compute)",
                    (gc.dev_resource_generate_desc)(&mut compute_desc, &mut compute_res, 1),
                )?;
                if worker_res.is_some() {
                    driver.check(
                        "cuGreenCtxCreate(worker)",
                        (gc.green_ctx_create)(
                            &mut partition.worker_green_ctx,
                            worker_desc,
                            device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        ),
                    )?;
                }
                if codec_res.is_some() {
                    driver.check(
                        "cuGreenCtxCreate(codec)",
                        (gc.green_ctx_create)(
                            &mut partition.codec_green_ctx,
                            codec_desc,
                            device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        ),
                    )?;
                }
                driver.check(
                    "cuGreenCtxCreate(compute)",
                    (gc.green_ctx_create)(
                        &mut partition.compute_green_ctx,
                        compute_desc,
                        device,
                        CU_GREEN_CTX_DEFAULT_STREAM,
                    ),
                )?;
                if worker_res.is_some() {
                    let mut actual_worker = DevResource::zeroed();
                    driver.check(
                        "cuGreenCtxGetDevResource(worker)",
                        (gc.green_ctx_get_dev_resource)(
                            partition.worker_green_ctx,
                            &mut actual_worker,
                            CU_DEV_RESOURCE_TYPE_SM,
                        ),
                    )?;
                    let actual_worker_sm = actual_worker.sm().ok_or_else(|| {
                        invalid("worker green context did not report an SM resource")
                    })?;
                    partition.worker_sm_count = actual_worker_sm.sm_count;
                    if partition.worker_sm_count == 0 {
                        return Err(invalid("worker green context partition has zero SMs"));
                    }
                }
                let mut actual_compute = DevResource::zeroed();
                driver.check(
                    "cuGreenCtxGetDevResource(compute)",
                    (gc.green_ctx_get_dev_resource)(
                        partition.compute_green_ctx,
                        &mut actual_compute,
                        CU_DEV_RESOURCE_TYPE_SM,
                    ),
                )?;
                let actual_compute_sm = actual_compute
                    .sm()
                    .ok_or_else(|| invalid("compute green context did not report an SM resource"))?;
                partition.compute_sm_count = actual_compute_sm.sm_count;
                partition.compute_coscheduled_alignment = actual_compute_sm.sm_coscheduled_alignment;
                partition.structured_split = structured_split;
                if codec_res.is_some() {
                    let mut actual_codec = DevResource::zeroed();
                    driver.check(
                        "cuGreenCtxGetDevResource(codec)",
                        (gc.green_ctx_get_dev_resource)(
                            partition.codec_green_ctx,
                            &mut actual_codec,
                            CU_DEV_RESOURCE_TYPE_SM,
                        ),
                    )?;
                    let actual_codec_sm = actual_codec
                        .sm()
                        .ok_or_else(|| invalid("codec green context did not report an SM resource"))?;
                    partition.codec_sm_count = actual_codec_sm.sm_count;
                    if partition.codec_sm_count == 0 {
                        return Err(invalid("codec green context partition has zero SMs"));
                    }
                }
                validate_actual_compute_partition(
                    actual_compute_sm,
                    required_min_compute_sms,
                    required_compute_coscheduled,
                    max_cluster_size,
                    structured_split,
                    request,
                )?;
                if !partition.worker_green_ctx.is_null() {
                    driver.check(
                        "cuCtxFromGreenCtx(worker)",
                        (gc.ctx_from_green_ctx)(
                            &mut partition.worker_context,
                            partition.worker_green_ctx,
                        ),
                    )?;
                }
                if !partition.codec_green_ctx.is_null() {
                    driver.check(
                        "cuCtxFromGreenCtx(codec)",
                        (gc.ctx_from_green_ctx)(
                            &mut partition.codec_context,
                            partition.codec_green_ctx,
                        ),
                    )?;
                }
                driver.check(
                    "cuCtxFromGreenCtx(compute)",
                    (gc.ctx_from_green_ctx)(
                        &mut partition.compute_context,
                        partition.compute_green_ctx,
                    ),
                )?;
                if !partition.worker_green_ctx.is_null() {
                    driver.check(
                        "cuGreenCtxStreamCreate(worker)",
                        (gc.green_ctx_stream_create)(
                            &mut partition.worker_stream,
                            partition.worker_green_ctx,
                            CU_STREAM_NON_BLOCKING,
                            0,
                        ),
                    )?;
                }
                driver.check(
                    "cuGreenCtxStreamCreate(compute)",
                    (gc.green_ctx_stream_create)(
                        &mut partition.compute_stream,
                        partition.compute_green_ctx,
                        CU_STREAM_NON_BLOCKING,
                        0,
                    ),
                )?;
                Ok(())
            }
        })();
        if !temp_green_ctx.is_null() {
            // SAFETY: Temporary remainder green context has no streams or work launched on it.
            unsafe {
                (gc.green_ctx_destroy)(temp_green_ctx);
            }
        }
        if let Err(error) = setup {
            // SAFETY: No work was launched on these newly created streams or contexts.
            unsafe {
                partition.destroy_streams(driver);
                partition.destroy_green_contexts(driver);
            }
            return Err(error);
        }
        Ok(partition)
    }

    /// Destroy the worker and compute streams after all work on them has drained.
    pub(super) unsafe fn destroy_streams(&mut self, driver: &Driver) {
        unsafe {
            if !self.worker_stream.is_null() {
                (driver.stream_destroy)(self.worker_stream);
                self.worker_stream = null_mut();
            }
            if !self.compute_stream.is_null() {
                (driver.stream_destroy)(self.compute_stream);
                self.compute_stream = null_mut();
            }
        }
    }

    /// Destroy all green contexts after streams, graphs, modules, and allocations are released.
    pub(super) unsafe fn destroy_green_contexts(&mut self, driver: &Driver) {
        self.worker_context = null_mut();
        self.codec_context = null_mut();
        self.compute_context = null_mut();
        let Some(gc) = driver.green_ctx.as_ref() else {
            self.worker_green_ctx = null_mut();
            self.codec_green_ctx = null_mut();
            self.compute_green_ctx = null_mut();
            return;
        };
        unsafe {
            if !self.worker_green_ctx.is_null() {
                (gc.green_ctx_destroy)(self.worker_green_ctx);
                self.worker_green_ctx = null_mut();
            }
            if !self.codec_green_ctx.is_null() {
                (gc.green_ctx_destroy)(self.codec_green_ctx);
                self.codec_green_ctx = null_mut();
            }
            if !self.compute_green_ctx.is_null() {
                (gc.green_ctx_destroy)(self.compute_green_ctx);
                self.compute_green_ctx = null_mut();
            }
        }
    }
}

/// Lock-free atomic read of a mapped-host `u64` counter array without GPU synchronization.
///
/// Returns an empty vector when the range is absent, unaligned, or would overflow address bounds.
///
/// # Safety
/// When `metrics_count > 0` and `metrics_address != 0`, `metrics_address` must point to
/// `metrics_count` live, 8-byte-aligned host-readable `u64` words.
unsafe fn read_mapped_counters(metrics_address: usize, metrics_count: usize) -> Vec<u64> {
    if metrics_count == 0
        || metrics_address == 0
        || metrics_address % std::mem::align_of::<u64>() != 0
    {
        return Vec::new();
    }
    let Some(bytes) = metrics_count.checked_mul(std::mem::size_of::<u64>()) else {
        return Vec::new();
    };
    if metrics_address.checked_add(bytes).is_none() {
        return Vec::new();
    }
    let mut values = Vec::with_capacity(metrics_count);
    for index in 0..metrics_count {
        let ptr = (metrics_address + index * std::mem::size_of::<u64>()) as *mut u64;
        // SAFETY: Validated mapped-host range aligned to 8 bytes and retained through teardown.
        values.push(unsafe { AtomicU64::from_ptr(ptr).load(Ordering::Acquire) });
    }
    values
}

/// Deterministic state machine governing start, stop, and atomic stop-flag updates.
struct PersistentWorkerMachine {
    state: WorkerState,
    stop_flag_address: usize,
}

impl PersistentWorkerMachine {
    fn new(stop_flag_address: usize) -> Self {
        Self {
            state: WorkerState::Idle,
            stop_flag_address,
        }
    }

    fn state(&self) -> WorkerState {
        self.state
    }

    /// Zero the mapped-host stop flag and invoke `launch` once.
    ///
    /// Calling `start` while already `Running` is an idempotent no-op.
    /// Calling `start` after `Stopped` or `FailedDrain` fails explicitly.
    ///
    /// # Safety
    /// `stop_flag_address` must point to live, 4-byte-aligned, host-writable memory.
    unsafe fn start(&mut self, launch: impl FnOnce() -> Result<()>) -> Result<()> {
        match self.state {
            WorkerState::Idle => {
                // SAFETY: Validated mapped-host address aligned to 4 bytes and retained through drain.
                unsafe {
                    AtomicU32::from_ptr(self.stop_flag_address as *mut u32)
                        .store(0, Ordering::Release);
                }
                launch()?;
                self.state = WorkerState::Running;
                Ok(())
            }
            WorkerState::Running => Ok(()),
            WorkerState::Draining => Err(invalid("persistent worker is draining")),
            WorkerState::Stopped => Err(invalid("persistent worker has already been stopped")),
            WorkerState::FailedDrain => Err(Error::execution(
                ExecutionError::Drain,
                "persistent worker failed to drain",
            )),
        }
    }

    /// Store `1u32` (Release) to the mapped-host stop flag, drain the worker stream, and return to
    /// `Idle` so a subsequent `start()` can relaunch the persistent worker graph on wake.
    ///
    /// Idempotent when `Idle`. Transitions to `FailedDrain` if `sync` fails.
    ///
    /// # Safety
    /// `stop_flag_address` must point to live, 4-byte-aligned, host-writable memory.
    unsafe fn pause_with_hook(
        &mut self,
        on_draining: impl FnOnce(),
        sync: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match self.state {
            WorkerState::Idle => Ok(()),
            WorkerState::Running => {
                on_draining();
                // SAFETY: Validated mapped-host address aligned to 4 bytes and retained through drain.
                unsafe {
                    AtomicU32::from_ptr(self.stop_flag_address as *mut u32)
                        .store(1, Ordering::Release);
                }
                match sync() {
                    Ok(()) => {
                        self.state = WorkerState::Idle;
                        Ok(())
                    }
                    Err(error) => {
                        self.state = WorkerState::FailedDrain;
                        Err(error)
                    }
                }
            }
            WorkerState::Draining => Err(invalid("persistent worker is already draining")),
            WorkerState::Stopped => Err(invalid("persistent worker has already been stopped")),
            WorkerState::FailedDrain => Err(Error::execution(
                ExecutionError::Drain,
                "persistent worker failed to drain",
            )),
        }
    }

    /// Store `1u32` (Release) to the mapped-host stop flag and invoke `sync` to drain the worker.
    ///
    /// Idempotent when `Idle` or `Stopped`. Transitions to `FailedDrain` if `sync` fails.
    ///
    /// # Safety
    /// `stop_flag_address` must point to live, 4-byte-aligned, host-writable memory.
    #[cfg(test)]
    unsafe fn stop(&mut self, sync: impl FnOnce() -> Result<()>) -> Result<()> {
        unsafe { self.stop_with_hook(|| {}, sync) }
    }

    unsafe fn stop_with_hook(
        &mut self,
        on_draining: impl FnOnce(),
        sync: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match self.state {
            WorkerState::Idle => {
                self.state = WorkerState::Stopped;
                Ok(())
            }
            WorkerState::Running => {
                on_draining();
                // SAFETY: Validated mapped-host address aligned to 4 bytes and retained through drain.
                unsafe {
                    AtomicU32::from_ptr(self.stop_flag_address as *mut u32)
                        .store(1, Ordering::Release);
                }
                match sync() {
                    Ok(()) => {
                        self.state = WorkerState::Stopped;
                        Ok(())
                    }
                    Err(error) => {
                        self.state = WorkerState::FailedDrain;
                        Err(error)
                    }
                }
            }
            WorkerState::Draining => Err(invalid("persistent worker is already draining")),
            WorkerState::Stopped => Ok(()),
            WorkerState::FailedDrain => Err(Error::execution(
                ExecutionError::Drain,
                "persistent worker failed to drain",
            )),
        }
    }
}

/// Poll a CUDA stream status against a bounded deadline, returning `ExecutionError::Drain`
/// if the stream does not finish within `timeout` or reports a driver error.
fn poll_stream_drain(
    timeout: Duration,
    mut query: impl FnMut() -> c_int,
    check_error: impl FnOnce(c_int) -> Result<()>,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    let mut polls: u32 = 0;
    loop {
        let status = query();
        if status == 0 {
            return Ok(());
        }
        if status != CUDA_ERROR_NOT_READY {
            return check_error(status).map_err(Error::drain);
        }
        if Instant::now() >= deadline {
            return Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "persistent worker stream did not drain within {} ms",
                    timeout.as_millis()
                ),
            ));
        }
        polls = polls.saturating_add(1);
        if polls < WORKER_DRAIN_SPIN_POLLS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(WORKER_DRAIN_POLL_INTERVAL);
        }
    }
}

/// Thread-safe runtime controller shared between `NativeResources` and `ExecutionManifest`.
pub(super) struct PersistentWorkerRuntime {
    name: String,
    worker_sm_count: u32,
    driver: Arc<Driver>,
    context: Handle,
    worker_stream: Handle,
    worker_graph: Handle,
    drain_timeout: Duration,
    metrics_address: usize,
    metrics_count: usize,
    metrics_live: RwLock<bool>,
    atomic_state: AtomicU8,
    machine: Mutex<PersistentWorkerMachine>,
}

// SAFETY: State transitions and CUDA driver calls are serialized by `self.machine`, every driver
// operation saves and restores the calling thread's CUDA context, and telemetry reads hold a
// shared `metrics_live` read guard while reading validated mapped-host memory so teardown waits
// for active readers before unmapping allocations.
unsafe impl Send for PersistentWorkerRuntime {}
unsafe impl Sync for PersistentWorkerRuntime {}

impl PersistentWorkerRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        name: String,
        worker_sm_count: u32,
        driver: Arc<Driver>,
        context: Handle,
        worker_stream: Handle,
        worker_graph: Handle,
        stop_flag_address: usize,
        metrics_address: usize,
        metrics_count: usize,
    ) -> Arc<Self> {
        Self::new_with_timeout(
            name,
            worker_sm_count,
            driver,
            context,
            worker_stream,
            worker_graph,
            stop_flag_address,
            metrics_address,
            metrics_count,
            WORKER_DRAIN_TIMEOUT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_timeout(
        name: String,
        worker_sm_count: u32,
        driver: Arc<Driver>,
        context: Handle,
        worker_stream: Handle,
        worker_graph: Handle,
        stop_flag_address: usize,
        metrics_address: usize,
        metrics_count: usize,
        drain_timeout: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            name,
            worker_sm_count,
            driver,
            context,
            worker_stream,
            worker_graph,
            drain_timeout,
            metrics_address,
            metrics_count,
            metrics_live: RwLock::new(metrics_count > 0 && metrics_address != 0),
            atomic_state: AtomicU8::new(WorkerState::Idle.to_u8()),
            machine: Mutex::new(PersistentWorkerMachine::new(stop_flag_address)),
        })
    }

    fn with_context(&self, operation: impl FnOnce() -> Result<()>) -> Result<()> {
        // SAFETY: `self.context` remains live while the worker is active or draining,
        // and the previous context is restored before returning.
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let result = operation();
            if had_previous && previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
            result
        }
    }

    pub(super) fn start(&self) -> Result<()> {
        let mut machine = self
            .machine
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: Mapped-host stop flag remains owned by `NativeResources` through teardown.
        let result = unsafe {
            machine.start(|| {
                self.with_context(|| {
                    self.driver.check(
                        "cuGraphLaunch(persistent_worker)",
                        (self.driver.graph_launch)(self.worker_graph, self.worker_stream),
                    )
                })
            })
        };
        self.atomic_state
            .store(machine.state().to_u8(), Ordering::Release);
        result
    }

    pub(super) fn pause(&self) -> Result<()> {
        let mut machine = self
            .machine
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: Mapped-host stop flag remains owned by `NativeResources` through teardown.
        let result = unsafe {
            machine.pause_with_hook(
                || {
                    self.atomic_state
                        .store(WorkerState::Draining.to_u8(), Ordering::Release);
                },
                || {
                    self.with_context(|| {
                        poll_stream_drain(
                            self.drain_timeout,
                            || (self.driver.stream_query)(self.worker_stream),
                            |status| self.driver.check("cuStreamQuery(persistent_worker)", status),
                        )
                    })
                },
            )
        };
        self.atomic_state
            .store(machine.state().to_u8(), Ordering::Release);
        result
    }

    pub(super) fn stop(&self) -> Result<()> {
        let mut machine = self
            .machine
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: Mapped-host stop flag remains owned by `NativeResources` through teardown.
        let result = unsafe {
            machine.stop_with_hook(
                || {
                    self.atomic_state
                        .store(WorkerState::Draining.to_u8(), Ordering::Release);
                },
                || {
                    self.with_context(|| {
                        poll_stream_drain(
                            self.drain_timeout,
                            || (self.driver.stream_query)(self.worker_stream),
                            |status| self.driver.check("cuStreamQuery(persistent_worker)", status),
                        )
                    })
                },
            )
        };
        self.atomic_state
            .store(machine.state().to_u8(), Ordering::Release);
        result
    }

    /// Lock-free read of the worker lifecycle state.
    pub(super) fn state(&self) -> WorkerState {
        WorkerState::from_u8(self.atomic_state.load(Ordering::Acquire))
    }

    /// Atomic read of the mapped-host counter array (empty when absent or unmapped).
    pub(super) fn read_metrics(&self) -> Vec<u64> {
        let live = self
            .metrics_live
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if !*live {
            return Vec::new();
        }
        // SAFETY: Holding the shared `metrics_live` read guard prevents teardown from unmapping
        // the validated mapped-host metrics range while counters are read.
        unsafe { read_mapped_counters(self.metrics_address, self.metrics_count) }
    }

    pub(super) fn metrics(&self) -> Option<Vec<u64>> {
        let live = self
            .metrics_live
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if !*live {
            return None;
        }
        // SAFETY: Holding the shared `metrics_live` read guard prevents teardown from unmapping
        // the validated mapped-host metrics range while counters are read.
        Some(unsafe { read_mapped_counters(self.metrics_address, self.metrics_count) })
    }

    /// Telemetry snapshot without blocking on lifecycle mutexes or GPU streams.
    pub(super) fn snapshot(&self) -> PersistentWorkerSnapshot {
        PersistentWorkerSnapshot {
            name: self.name.clone(),
            worker_sm_count: self.worker_sm_count,
            state: self.state(),
            counters: self.read_metrics(),
        }
    }

    /// Drain active counter readers and prevent future reads before mapped-host allocations unmap.
    pub(super) fn invalidate_metrics(&self) {
        let mut live = self
            .metrics_live
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        *live = false;
    }

    pub(super) fn control(self: &Arc<Self>) -> PersistentWorkerControl {
        let start_handle = Arc::clone(self);
        let stop_handle = Arc::clone(self);
        let metrics_handle = Arc::clone(self);
        let snapshot_handle = Arc::clone(self);
        PersistentWorkerControl::new(
            Arc::new(move || start_handle.start()),
            Arc::new(move || stop_handle.stop()),
            Arc::new(move || metrics_handle.metrics()),
            Arc::new(move || snapshot_handle.snapshot()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn read_test_counters(owner: &super::super::NativeResources) -> [u64; 2] {
        let base = owner.allocation("worker_ctrl").unwrap().address + 64;
        // SAFETY: `worker_ctrl` is a live mapped-host allocation owned by `owner`, and offset 64
        // is 8-byte aligned with room for two `u64` words.
        unsafe {
            let first = AtomicU64::from_ptr(base as *mut u64).load(Ordering::Acquire);
            let second = AtomicU64::from_ptr((base + 8) as *mut u64).load(Ordering::Acquire);
            [first, second]
        }
    }

    unsafe fn query_context_limit(driver: &Driver, context: Handle, limit: i32) -> usize {
        unsafe {
            let mut previous = null_mut();
            let had_previous = (driver.context_get)(&mut previous) == 0;
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            let mut observed = 0usize;
            let queried = driver.check(
                "cuCtxGetLimit",
                (driver.context_get_limit)(&mut observed, limit),
            );
            if had_previous && previous != context {
                let _ = (driver.context_set)(previous);
            }
            queried.unwrap();
            observed
        }
    }

    struct TestFiles(std::collections::HashMap<String, Vec<u8>>);

    impl super::super::payload::Files for TestFiles {
        fn span<'a>(
            &self,
            _core: &'a super::super::format::Core,
            _key: &str,
        ) -> Result<&'a super::super::protobuf::wire::Span> {
            Err(invalid("unused test span"))
        }
        fn source(
            &self,
            _span: &super::super::protobuf::wire::Span,
        ) -> Result<(&super::super::archive::PayloadFile, u64)> {
            Err(invalid("unused test source"))
        }
        fn read(&self, _core: &super::super::format::Core, key: &str) -> Result<Vec<u8>> {
            self.0
                .get(key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing test resource {key}")))
        }
        fn records<'a>(
            &'a self,
            _core: &super::super::format::Core,
            key: &str,
        ) -> Result<super::super::payload::RecordReader<'a>> {
            let bytes = self
                .0
                .get(key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing test record resource {key}")))?;
            Ok(super::super::payload::RecordReader::Slice { bytes, position: 0 })
        }
        fn path(&self) -> &std::path::Path {
            std::path::Path::new("")
        }
        fn source_index(&self, _span: &super::super::protobuf::wire::Span) -> Result<usize> {
            Err(invalid("unused test source_index"))
        }
        fn asset_path(
            &self,
            _span: &super::super::protobuf::wire::Span,
        ) -> Result<std::path::PathBuf> {
            Err(invalid("unused test asset_path"))
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<std::sync::Arc<std::fs::File>>> {
            Ok(Vec::new())
        }
        fn direct_files(
            &self,
        ) -> Box<dyn Iterator<Item = Result<std::sync::Arc<std::fs::File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &super::super::format::Core) -> Result<()> {
            Ok(())
        }
        fn resource_reader<'a>(
            &'a self,
            _core: &super::super::format::Core,
            _key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            Err(invalid("unused test resource_reader"))
        }
    }

    #[test]
    fn lifecycle_start_is_idempotent_and_stop_signals_flag_once() {
        let flag = AtomicU32::new(7);
        let metrics = [AtomicU64::new(11), AtomicU64::new(29)];
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        assert_eq!(machine.state(), WorkerState::Idle);
        let mut launches = 0usize;
        let mut syncs = 0usize;
        unsafe {
            machine
                .start(|| {
                    assert_eq!(flag.load(Ordering::Acquire), 0);
                    launches += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(machine.state(), WorkerState::Running);
            // Second start is idempotent and does not launch again.
            machine
                .start(|| {
                    launches += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(launches, 1);
            assert_eq!(
                read_mapped_counters(metrics.as_ptr() as usize, metrics.len()),
                vec![11, 29]
            );

            // Stop stores 1u32 before syncing and transitions to Stopped.
            machine
                .stop(|| {
                    assert_eq!(flag.load(Ordering::Acquire), 1);
                    syncs += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(machine.state(), WorkerState::Stopped);
            assert_eq!(syncs, 1);

            // Double stop is idempotent and does not sync again.
            machine
                .stop(|| {
                    syncs += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(syncs, 1);

            // Restart after stop is rejected.
            assert!(machine.start(|| Ok(())).is_err());
        }
    }

    #[test]
    fn stop_before_start_transitions_without_cuda_sync() {
        let flag = AtomicU32::new(0);
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        let mut syncs = 0usize;
        unsafe {
            machine
                .stop(|| {
                    syncs += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(syncs, 0);
            assert_eq!(machine.state(), WorkerState::Stopped);
            assert!(read_mapped_counters(0, 0).is_empty());
        }
    }

    #[test]
    fn launch_failure_leaves_worker_idle_and_drain_failure_is_sticky() {
        let flag = AtomicU32::new(9);
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        unsafe {
            assert!(
                machine
                    .start(|| Err(invalid("injected launch error")))
                    .is_err()
            );
            assert_eq!(machine.state(), WorkerState::Idle);
            assert_eq!(flag.load(Ordering::Acquire), 0);

            machine.start(|| Ok(())).unwrap();
            assert_eq!(machine.state(), WorkerState::Running);

            assert!(
                machine
                    .stop(|| Err(Error::execution(ExecutionError::Drain, "stuck stream")))
                    .is_err()
            );
            assert_eq!(machine.state(), WorkerState::FailedDrain);
            assert_eq!(flag.load(Ordering::Acquire), 1);

            // Subsequent stop and start both surface FailedDrain without re-invoking callbacks.
            assert!(machine.stop(|| Ok(())).is_err());
            assert!(machine.start(|| Ok(())).is_err());
        }
    }

    #[test]
    fn pause_transitions_to_idle_allows_restart_and_drain_failure_is_sticky() {
        let flag = AtomicU32::new(7);
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        let mut launches = 0usize;
        let mut drains = 0usize;
        unsafe {
            // Pausing while Idle is a no-op.
            machine
                .pause_with_hook(
                    || {},
                    || {
                        drains += 1;
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(drains, 0);
            assert_eq!(machine.state(), WorkerState::Idle);

            // Idle -> Running -> pause -> Idle -> start -> Running -> stop -> Stopped.
            machine
                .start(|| {
                    launches += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(launches, 1);
            assert_eq!(machine.state(), WorkerState::Running);
            assert_eq!(flag.load(Ordering::Acquire), 0);

            machine
                .pause_with_hook(
                    || {},
                    || {
                        drains += 1;
                        assert_eq!(flag.load(Ordering::Acquire), 1);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(drains, 1);
            assert_eq!(machine.state(), WorkerState::Idle);

            machine
                .start(|| {
                    launches += 1;
                    assert_eq!(flag.load(Ordering::Acquire), 0);
                    Ok(())
                })
                .unwrap();
            assert_eq!(launches, 2);
            assert_eq!(machine.state(), WorkerState::Running);

            // Pause drain failure transitions to sticky FailedDrain and blocks restart.
            assert!(
                machine
                    .pause_with_hook(
                        || {},
                        || Err(Error::execution(
                            ExecutionError::Drain,
                            "stuck during pause"
                        ))
                    )
                    .is_err()
            );
            assert_eq!(machine.state(), WorkerState::FailedDrain);
            assert!(machine.start(|| Ok(())).is_err());
            assert!(machine.pause_with_hook(|| {}, || Ok(())).is_err());
        }
    }

    #[test]
    fn dev_sm_resource_group_params_matches_cuda_abi() {
        assert_eq!(std::mem::size_of::<DevSmResourceGroupParams>(), 64);
        assert_eq!(std::mem::align_of::<DevSmResourceGroupParams>(), 4);
    }

    #[test]
    fn plan_sm_split_aligns_worker_and_discovers_structured_compute_group() {
        let worker = |n| PartitionRequest::Worker(NonZeroU32::new(n).unwrap());
        let worker_codec = |n| PartitionRequest::WorkerAndCodec(NonZeroU32::new(n).unwrap());

        assert_eq!(PartitionRequest::from_options(None, false).unwrap(), None);
        assert!(PartitionRequest::from_options(Some(0), false).is_err());
        assert!(PartitionRequest::from_options(Some(0), true).is_err());
        assert_eq!(
            PartitionRequest::from_options(None, true).unwrap(),
            Some(PartitionRequest::Codec)
        );
        assert_eq!(
            PartitionRequest::from_options(Some(8), false).unwrap(),
            Some(worker(8))
        );
        assert_eq!(
            PartitionRequest::from_options(Some(8), true).unwrap(),
            Some(worker_codec(8))
        );

        let sm103 = DevSmResource {
            sm_count: 152,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let plan = plan_sm_split(sm103, worker(8), 0, 0).unwrap();
        assert_eq!(plan.min_compute_coscheduled, 8);
        assert_eq!(plan.worker_index, Some(0));
        assert_eq!(plan.codec_index, None);
        assert_eq!(plan.compute_index, 1);
        assert_eq!(plan.primary.len(), 2);
        assert_eq!(plan.primary[0].sm_count, 8);
        assert_eq!(plan.primary[0].coscheduled_sm_count, 8);
        assert_eq!(plan.primary[0].flags, 0);
        assert_eq!(plan.primary[1].sm_count, 0);
        assert_eq!(plan.primary[1].coscheduled_sm_count, 16);
        assert_eq!(plan.primary[1].flags, CU_DEV_SM_RESOURCE_GROUP_BACKFILL);
        let fallback = plan.fallback.expect("expected baseline fallback plan");
        assert_eq!(fallback[0].sm_count, 8);
        assert_eq!(fallback[1].coscheduled_sm_count, 8);
        assert_eq!(fallback[1].flags, CU_DEV_SM_RESOURCE_GROUP_BACKFILL);

        // Unaligned requests round up to co-scheduled alignment.
        let rounded = plan_sm_split(sm103, worker(4), 0, 0).unwrap();
        assert_eq!(rounded.primary[0].sm_count, 8);
        assert_eq!(rounded.primary[1].coscheduled_sm_count, 16);
        let rounded_12 = plan_sm_split(sm103, worker(12), 0, 0).unwrap();
        assert_eq!(rounded_12.primary[0].sm_count, 16);
        assert_eq!(rounded_12.primary[1].coscheduled_sm_count, 16);

        // Remaining compute SMs below 16 stay at the device's baseline co-scheduled alignment.
        let narrow = plan_sm_split(sm103, worker(144), 0, 0).unwrap();
        assert_eq!(narrow.primary[0].sm_count, 144);
        assert_eq!(narrow.primary[1].coscheduled_sm_count, 8);
        assert!(narrow.fallback.is_none());

        // Requests leaving fewer than one aligned compute partition fail.
        assert!(plan_sm_split(sm103, worker(145), 0, 0).is_err());
        assert!(plan_sm_split(sm103, worker(152), 0, 0).is_err());

        // Two-way (codec, compute) split without a persistent worker isolates codec SMs fleet-wide.
        let two_way_codec = plan_sm_split(sm103, PartitionRequest::Codec, 0, 0).unwrap();
        assert_eq!(two_way_codec.worker_index, None);
        assert_eq!(two_way_codec.codec_index, Some(0));
        assert_eq!(two_way_codec.compute_index, 1);
        assert_eq!(two_way_codec.primary.len(), 2);
        assert_eq!(two_way_codec.primary[0].sm_count, 8);
        assert_eq!(two_way_codec.primary[0].coscheduled_sm_count, 8);
        assert_eq!(two_way_codec.primary[0].flags, 0);
        assert_eq!(two_way_codec.primary[1].sm_count, 0);
        assert_eq!(two_way_codec.primary[1].coscheduled_sm_count, 16);
        assert_eq!(two_way_codec.primary[1].flags, CU_DEV_SM_RESOURCE_GROUP_BACKFILL);
        assert!(two_way_codec.fallback.is_some());

        // Explicit max_cluster_size=16 requires 16-SM co-scheduling with no fallback to 8.
        let cluster16 = plan_sm_split(sm103, PartitionRequest::Codec, 128, 16).unwrap();
        assert_eq!(cluster16.min_compute_coscheduled, 16);
        assert_eq!(cluster16.min_compute_sms, 128);
        assert_eq!(cluster16.primary[1].coscheduled_sm_count, 16);
        assert!(cluster16.fallback.is_none());

        // Insufficient compute SMs for declared min_compute_sms fails closed with CPU fallback hint.
        let min_sm_err = plan_sm_split(sm103, PartitionRequest::Codec, 148, 8)
            .err()
            .expect("144 remaining SMs cannot satisfy min_compute_sms=148")
            .to_string();
        assert!(
            min_sm_err.contains("--lossless-kv-compression cpu") && min_sm_err.contains("148"),
            "unexpected min_compute_sms error: {min_sm_err}"
        );

        // Three-way split reserves one aligned codec partition while keeping 16-CTA compute alignment.
        let three_way = plan_sm_split(sm103, worker_codec(8), 0, 0).unwrap();
        assert_eq!(three_way.worker_index, Some(0));
        assert_eq!(three_way.codec_index, Some(1));
        assert_eq!(three_way.compute_index, 2);
        assert_eq!(three_way.primary.len(), 3);
        assert_eq!(three_way.primary[0].sm_count, 8);
        assert_eq!(three_way.primary[1].sm_count, 8);
        assert_eq!(three_way.primary[1].coscheduled_sm_count, 8);
        assert_eq!(three_way.primary[1].flags, 0);
        assert_eq!(three_way.primary[2].sm_count, 0);
        assert_eq!(three_way.primary[2].coscheduled_sm_count, 16);
        assert_eq!(three_way.primary[2].flags, CU_DEV_SM_RESOURCE_GROUP_BACKFILL);
        let three_fallback = three_way.fallback.expect("expected 3-way baseline fallback");
        assert_eq!(three_fallback[2].coscheduled_sm_count, 8);

        // Small GPU without room for worker + codec + compute returns an actionable CPU fallback error.
        let small_sm103 = DevSmResource {
            sm_count: 16,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let small_err = plan_sm_split(small_sm103, worker_codec(8), 0, 0)
            .err()
            .expect("16-SM device cannot fit three 8-SM partitions")
            .to_string();
        assert!(
            small_err.contains("--lossless-kv-compression cpu"),
            "unexpected small-device error: {small_err}"
        );

        // SM8x devices use 2-SM co-scheduling alignment with no 16-CTA upgrade.
        let sm80 = DevSmResource {
            sm_count: 108,
            min_sm_partition_size: 2,
            sm_coscheduled_alignment: 2,
            flags: 0,
        };
        let plan80 = plan_sm_split(sm80, worker(6), 0, 0).unwrap();
        assert_eq!(plan80.min_compute_coscheduled, 2);
        assert_eq!(plan80.primary[0].sm_count, 6);
        assert_eq!(plan80.primary[0].coscheduled_sm_count, 2);
        assert_eq!(plan80.primary[1].sm_count, 0);
        assert_eq!(plan80.primary[1].coscheduled_sm_count, 2);
        assert_eq!(plan80.primary[1].flags, CU_DEV_SM_RESOURCE_GROUP_BACKFILL);
        assert!(plan80.fallback.is_none());
        let plan80_codec = plan_sm_split(sm80, worker_codec(6), 0, 0).unwrap();
        assert_eq!(plan80_codec.codec_index, Some(1));
        assert_eq!(plan80_codec.compute_index, 2);
        assert_eq!(plan80_codec.primary[1].sm_count, 2);
        assert_eq!(plan80_codec.primary[2].coscheduled_sm_count, 2);
        assert!(plan80_codec.fallback.is_none());
    }

    #[test]
    fn split_sm_groups_retries_baseline_alignment_when_driver_rejects_cluster16() {
        let worker = |n| PartitionRequest::Worker(NonZeroU32::new(n).unwrap());
        let worker_codec = |n| PartitionRequest::WorkerAndCodec(NonZeroU32::new(n).unwrap());
        let sm103 = DevSmResource {
            sm_count: 152,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };

        // Primary 16-SM compute alignment succeeds without invoking fallback.
        let mut seen = Vec::new();
        let plan = plan_sm_split(sm103, worker(8), 0, 0).unwrap();
        let (status, active) = split_sm_groups(&plan, |params| {
            seen.push(params[1].coscheduled_sm_count);
            0
        });
        assert_eq!(status, 0);
        assert_eq!(seen, vec![16]);
        assert_eq!(active[1].coscheduled_sm_count, 16);

        // Driver rejection of 16 falls back to the device's 8-SM co-scheduled alignment.
        let mut seen_fallback = Vec::new();
        let (status, active) = split_sm_groups(&plan, |params| {
            seen_fallback.push(params[1].coscheduled_sm_count);
            if params[1].coscheduled_sm_count == 16 {
                1
            } else {
                0
            }
        });
        assert_eq!(status, 0);
        assert_eq!(seen_fallback, vec![16, 8]);
        assert_eq!(active[1].coscheduled_sm_count, 8);

        // Three-way fallback also retries compute group 2 at baseline alignment.
        let mut seen_three = Vec::new();
        let plan_three = plan_sm_split(sm103, worker_codec(8), 0, 0).unwrap();
        let (status, active) = split_sm_groups(&plan_three, |params| {
            assert_eq!(params.len(), 3);
            seen_three.push(params[2].coscheduled_sm_count);
            if params[2].coscheduled_sm_count == 16 {
                1
            } else {
                0
            }
        });
        assert_eq!(status, 0);
        assert_eq!(seen_three, vec![16, 8]);
        assert_eq!(active[2].coscheduled_sm_count, 8);

        // Two-way (codec, compute) fallback retries compute group 1 at baseline alignment.
        let mut seen_two_codec = Vec::new();
        let plan_two_codec = plan_sm_split(sm103, PartitionRequest::Codec, 0, 0).unwrap();
        let (status, active) = split_sm_groups(&plan_two_codec, |params| {
            assert_eq!(params.len(), 2);
            seen_two_codec.push(params[1].coscheduled_sm_count);
            if params[1].coscheduled_sm_count == 16 {
                1
            } else {
                0
            }
        });
        assert_eq!(status, 0);
        assert_eq!(seen_two_codec, vec![16, 8]);
        assert_eq!(active[1].coscheduled_sm_count, 8);
    }

    #[test]
    fn plan_split_by_count_and_actual_alignment_validation_cover_r580_and_downgrades() {
        let worker_codec = PartitionRequest::WorkerAndCodec(NonZeroU32::new(8).unwrap());
        let gb10 = DevSmResource {
            sm_count: 48,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let two_way_gb10 = plan_sm_split(gb10, PartitionRequest::Codec, 0, 0).unwrap();
        let (compute_target, reserved, flags) = plan_split_by_count(gb10, &two_way_gb10).unwrap();
        assert_eq!((compute_target, reserved), (40, 8));
        assert_eq!(flags, &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 0]);

        let three_way_gb10 = plan_sm_split(gb10, worker_codec, 0, 0).unwrap();
        let (compute_target, reserved, flags) =
            plan_split_by_count(gb10, &three_way_gb10).unwrap();
        assert_eq!((compute_target, reserved), (32, 16));
        assert_eq!(flags, &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 0]);

        // Non-multiple-of-8 device (188-SM SM120) floors compute_target to an 8-SM multiple.
        let sm120 = DevSmResource {
            sm_count: 188,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let two_way_120 = plan_sm_split(sm120, PartitionRequest::Codec, 0, 0).unwrap();
        let (compute_target, reserved, _) = plan_split_by_count(sm120, &two_way_120).unwrap();
        assert_eq!((compute_target, reserved), (176, 8));

        // Explicit max_cluster_size=16 tries only MAX_POTENTIAL_CLUSTER_SIZE without flags=0 fallback.
        let cluster16 = plan_sm_split(sm120, PartitionRequest::Codec, 128, 16).unwrap();
        let (_, _, flags16) = plan_split_by_count(sm120, &cluster16).unwrap();
        assert_eq!(flags16, &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE]);

        // If min_compute_sms exceeds the aligned SplitByCount target (180 > 176), fail closed.
        let tight_120 = plan_sm_split(sm120, PartitionRequest::Codec, 180, 0).unwrap();
        let err = plan_split_by_count(sm120, &tight_120).unwrap_err().to_string();
        assert!(err.contains("--lossless-kv-compression cpu"), "{err}");

        // Structured split must reject driver downgrade below required alignment (8 < 16).
        let downgraded = DevSmResource {
            sm_count: 144,
            min_sm_partition_size: 2,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        assert!(
            validate_actual_compute_partition(
                downgraded,
                128,
                16,
                16,
                true,
                PartitionRequest::Codec,
            )
            .is_err()
        );
        let honored = DevSmResource {
            sm_coscheduled_alignment: 16,
            ..downgraded
        };
        validate_actual_compute_partition(honored, 128, 16, 16, true, PartitionRequest::Codec)
            .unwrap();

        // Count-based split on GB10 R580 reports TPC re-split granularity 2 on created green
        // contexts; allow cluster sizes within sm_count (4 <= 40) to be checked fail-closed per
        // kernel via cuOccupancyMaxPotentialClusterSize + cuOccupancyMaxActiveClusters, while
        // rejecting zero alignment, cluster sizes exceeding sm_count, and structured downgrades.
        let gb10_tpc2 = DevSmResource {
            sm_count: 40,
            min_sm_partition_size: 2,
            sm_coscheduled_alignment: 2,
            flags: 0,
        };
        validate_actual_compute_partition(gb10_tpc2, 0, 8, 0, false, PartitionRequest::Codec)
            .unwrap();
        validate_actual_compute_partition(gb10_tpc2, 0, 8, 1, false, PartitionRequest::Codec)
            .unwrap();
        validate_actual_compute_partition(gb10_tpc2, 0, 8, 4, false, PartitionRequest::Codec)
            .unwrap();
        let too_wide_err =
            validate_actual_compute_partition(gb10_tpc2, 0, 8, 48, false, PartitionRequest::Codec)
                .unwrap_err()
                .to_string();
        assert!(
            too_wide_err.contains("--lossless-kv-compression cpu"),
            "{too_wide_err}"
        );
        assert!(
            validate_actual_compute_partition(gb10_tpc2, 0, 8, 4, true, PartitionRequest::Codec)
                .is_err()
        );
        let zero_align = DevSmResource {
            sm_coscheduled_alignment: 0,
            ..gb10_tpc2
        };
        assert!(
            validate_actual_compute_partition(zero_align, 0, 8, 0, false, PartitionRequest::Codec)
                .is_err()
        );
    }

    #[test]
    fn choose_split_by_count_keeps_full_valid_partition_and_bounds_fallback_step_down() {
        let make_sm = |sm_count: u32, align: u32| -> DevResource {
            let mut res = DevResource::zeroed();
            res.kind = CU_DEV_RESOURCE_TYPE_SM;
            res.data.sm = DevSmResource {
                sm_count,
                min_sm_partition_size: align,
                sm_coscheduled_alignment: align,
                flags: 0,
            };
            res
        };
        let gb10 = DevSmResource {
            sm_count: 48,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };

        // 1. GB10 R580 with max_cluster_size=4: 40 with MAX_POTENTIAL_CLUSTER_SIZE rounds to 48
        // (0 remainder), then 40 with flags=0 returns 40 SMs (align=2) + 8 codec SMs. Must retain
        // the full 40-SM partition without sacrificing SMs on reported alignment alone.
        let plan4 = plan_sm_split(gb10, PartitionRequest::Codec, 0, 4).unwrap();
        let (compute_target, reserved, flags) = plan_split_by_count(gb10, &plan4).unwrap();
        assert_eq!((compute_target, reserved), (40, 8));
        assert_eq!(
            flags,
            &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 0]
        );
        let mut seen = Vec::new();
        let (comp, rem) = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |fl, target| {
                seen.push((fl, target));
                if target == 40 && fl == CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE {
                    Ok((1, make_sm(48, 8), DevResource::zeroed()))
                } else {
                    Ok((1, make_sm(target, 2), make_sm(48 - target, 2)))
                }
            },
        )
        .unwrap();
        assert_eq!(comp.sm().unwrap().sm_count, 40);
        assert_eq!(rem.sm().unwrap().sm_count, 8);
        assert_eq!(
            seen,
            vec![
                (CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 40),
                (0, 40),
            ]
        );

        // 2. When Pass 1 fails across all flag attempts (40 rounds up to 48 with 0 remainder) and
        // min_compute_sms=36, one bounded step-down requests 32 which CUDA rounds upward to 36
        // SMs + 12 remainder SMs, satisfying min_compute_sms=36.
        let plan_round_up = plan_sm_split(gb10, PartitionRequest::Codec, 36, 4).unwrap();
        let (target_ru, reserved_ru, flags_ru) = plan_split_by_count(gb10, &plan_round_up).unwrap();
        assert_eq!((target_ru, reserved_ru), (40, 8));
        let (comp_ru, rem_ru) = choose_split_by_count(
            gb10,
            &plan_round_up,
            target_ru,
            reserved_ru,
            flags_ru,
            |fl, target| {
                if target == 40 && fl == CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE {
                    Ok((1, make_sm(48, 8), DevResource::zeroed()))
                } else if target == 40 {
                    Err((
                        super::super::driver::CUDA_ERROR_INVALID_VALUE,
                        invalid("unflagged 40 rejected"),
                    ))
                } else if target == 32 && fl == CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE
                {
                    Ok((1, make_sm(36, 2), make_sm(12, 2)))
                } else {
                    Err((
                        super::super::driver::CUDA_ERROR_INVALID_VALUE,
                        invalid("unexpected target"),
                    ))
                }
            },
        )
        .unwrap();
        assert_eq!(comp_ru.sm().unwrap().sm_count, 36);
        assert_eq!(rem_ru.sm().unwrap().sm_count, 12);

        // 3. Step-down is strictly bounded to ONE baseline quantum (never collapses a 152-SM GPU
        // down to 16 SMs), and when the single retry also fails, the primary (maximal target)
        // error is preserved.
        let sm103 = DevSmResource {
            sm_count: 152,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let plan16 = plan_sm_split(sm103, PartitionRequest::Codec, 0, 16).unwrap();
        let (target16, reserved16, flags16) = plan_split_by_count(sm103, &plan16).unwrap();
        assert_eq!((target16, reserved16), (144, 8));
        assert_eq!(
            flags16,
            &[CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE]
        );
        let mut probed_targets = Vec::new();
        let err = choose_split_by_count(
            sm103,
            &plan16,
            target16,
            reserved16,
            flags16,
            |_fl, target| {
                probed_targets.push(target);
                if target == 144 {
                    Ok((1, make_sm(152, 8), DevResource::zeroed()))
                } else {
                    Err((
                        super::super::driver::CUDA_ERROR_INVALID_VALUE,
                        invalid("stepped-down probe error"),
                    ))
                }
            },
        )
        .err()
        .expect("must fail after single bounded step-down")
        .to_string();
        assert_eq!(probed_targets, vec![144, 136]);
        assert!(
            err.contains("SM split remainder (0 SMs) is below reserved 8 SMs"),
            "must preserve primary maximal-target error, got: {err}"
        );
        assert!(err.contains("--lossless-kv-compression cpu"), "{err}");

        // 4. Unclustered cores (max_cluster_size == 0) never step down on failure.
        let plan0 = plan_sm_split(gb10, PartitionRequest::Codec, 0, 0).unwrap();
        let (target0, reserved0, flags0) = plan_split_by_count(gb10, &plan0).unwrap();
        let mut unclustered_targets = Vec::new();
        assert!(
            choose_split_by_count(gb10, &plan0, target0, reserved0, flags0, |_fl, target| {
                unclustered_targets.push(target);
                Ok((1, make_sm(48, 8), DevResource::zeroed()))
            })
            .is_err()
        );
        assert_eq!(unclustered_targets, vec![40, 40]);

        // 5. SM8x (baseline < 8) preserves flags=[0] without injecting MAX_POTENTIAL_CLUSTER_SIZE.
        let sm80 = DevSmResource {
            sm_count: 108,
            min_sm_partition_size: 2,
            sm_coscheduled_alignment: 2,
            flags: 0,
        };
        let plan_sm80 = plan_sm_split(sm80, PartitionRequest::Codec, 0, 2).unwrap();
        let (target80, reserved80, flags80) = plan_split_by_count(sm80, &plan_sm80).unwrap();
        assert_eq!((target80, reserved80), (106, 2));
        assert_eq!(flags80, &[0]);

        // 6. Arbitrary non-geometry driver failures (for example CUDA_ERROR_NOT_SUPPORTED = 801)
        // must never trigger Pass-2 step-down.
        let mut non_geom_targets = Vec::new();
        let non_geom_err = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |_fl, target| {
                non_geom_targets.push(target);
                Err((
                    801,
                    invalid("cuDevSmResourceSplitByCount failed with status 801"),
                ))
            },
        )
        .err()
        .expect("non-geometry driver failure must fail without step-down")
        .to_string();
        assert_eq!(non_geom_targets, vec![40, 40]);
        assert!(non_geom_err.contains("status 801"), "{non_geom_err}");

        // 7. Mixed non-geometry failure (malformed nb_groups != 1) on an earlier flag attempt
        // followed by a remainder shortfall on a later flag attempt must NOT trigger Pass-2
        // step-down and must surface the non-geometry failure deterministically.
        let mut mixed_targets = Vec::new();
        let mixed_err = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |fl, target| {
                mixed_targets.push(target);
                if fl == CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE {
                    Ok((2, make_sm(40, 2), make_sm(8, 2)))
                } else {
                    Ok((1, make_sm(48, 8), DevResource::zeroed()))
                }
            },
        )
        .err()
        .expect("mixed non-geometry + geometry failure must fail without step-down")
        .to_string();
        assert_eq!(mixed_targets, vec![40, 40]);
        assert!(
            mixed_err.contains("returned 2 compute groups"),
            "{mixed_err}"
        );

        // 8. CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION (915) at the maximal target is a documented
        // geometry shortfall for cuDevSmResourceSplitByCount and triggers Pass-2 bounded step-down.
        let mut geom_915_targets = Vec::new();
        let (c915, r915) = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |fl, target| {
                geom_915_targets.push((fl, target));
                if target == 40 {
                    Err((
                        super::super::driver::CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION,
                        invalid("cuDevSmResourceSplitByCount returned 915"),
                    ))
                } else {
                    Ok((1, make_sm(32, 2), make_sm(16, 2)))
                }
            },
        )
        .expect("status 915 at maximal target must trigger Pass-2 step-down");
        assert_eq!(c915.sm().unwrap().sm_count, 32);
        assert_eq!(r915.sm().unwrap().sm_count, 16);
        assert_eq!(
            geom_915_targets,
            vec![
                (CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 40),
                (0, 40),
                (CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 32),
            ]
        );

        // 9. nb_groups == 0 at the maximal target is also a documented geometry shortfall and
        // triggers Pass-2 bounded step-down.
        let mut zero_grp_targets = Vec::new();
        let (c0, r0) = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |fl, target| {
                zero_grp_targets.push((fl, target));
                if target == 40 {
                    Ok((0, DevResource::zeroed(), make_sm(48, 8)))
                } else {
                    Ok((1, make_sm(32, 2), make_sm(16, 2)))
                }
            },
        )
        .expect("nb_groups == 0 at maximal target must trigger Pass-2 step-down");
        assert_eq!(c0.sm().unwrap().sm_count, 32);
        assert_eq!(r0.sm().unwrap().sm_count, 16);
        assert_eq!(
            zero_grp_targets,
            vec![
                (CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 40),
                (0, 40),
                (CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE, 32),
            ]
        );

        // 10. Unexpected non-zero, non-SM resource kinds still fail immediately as NonGeometry
        // without stepping down and preserve the CPU codec fallback hint.
        let mut bogus_rem = DevResource::zeroed();
        bogus_rem.kind = 99;
        let mut bogus_rem_targets = Vec::new();
        let bogus_rem_err = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |_fl, target| {
                bogus_rem_targets.push(target);
                Ok((1, make_sm(40, 8), bogus_rem))
            },
        )
        .err()
        .expect("unexpected non-SM remainder kind must fail without step-down")
        .to_string();
        assert_eq!(bogus_rem_targets, vec![40, 40]);
        assert!(
            bogus_rem_err.contains("SM split remainder did not return an SM resource"),
            "{bogus_rem_err}"
        );
        assert!(
            bogus_rem_err.contains("--lossless-kv-compression cpu"),
            "{bogus_rem_err}"
        );

        let mut bogus_compute = DevResource::zeroed();
        bogus_compute.kind = 99;
        let bogus_compute_err = choose_split_by_count(
            gb10,
            &plan4,
            compute_target,
            reserved,
            flags,
            |_fl, _target| Ok((1, bogus_compute, make_sm(8, 8))),
        )
        .err()
        .expect("unexpected non-SM compute kind must fail")
        .to_string();
        assert!(
            bogus_compute_err.contains("compute SM split did not return an SM resource"),
            "{bogus_compute_err}"
        );
        assert!(
            bogus_compute_err.contains("--lossless-kv-compression cpu"),
            "{bogus_compute_err}"
        );
    }

    #[test]
    fn preflight_structured_and_count_splits_validate_same_plan_bounds_as_create() {
        let make_sm = |sm_count: u32, align: u32| -> DevResource {
            let mut res = DevResource::zeroed();
            res.kind = CU_DEV_RESOURCE_TYPE_SM;
            res.data.sm = DevSmResource {
                sm_count,
                min_sm_partition_size: align,
                sm_coscheduled_alignment: align,
                flags: 0,
            };
            res
        };
        let sm103 = DevSmResource {
            sm_count: 152,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };

        // Structured split preflight: passes valid 2-way (codec=8, compute=144, align=16),
        // rejects downgraded alignment (8 < 16) and short compute SMs with CPU codec guidance.
        preflight_structured_split(
            sm103,
            PartitionRequest::Codec,
            128,
            16,
            |groups, _params| {
                groups[0] = make_sm(8, 8);
                groups[1] = make_sm(144, 16);
                0
            },
            |status| {
                if status == 0 {
                    Ok(())
                } else {
                    Err(invalid("split err"))
                }
            },
        )
        .unwrap();

        let align_err = preflight_structured_split(
            sm103,
            PartitionRequest::Codec,
            128,
            16,
            |groups, _params| {
                groups[0] = make_sm(8, 8);
                groups[1] = make_sm(144, 8);
                0
            },
            |status| {
                if status == 0 {
                    Ok(())
                } else {
                    Err(invalid("split err"))
                }
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            align_err.contains("--lossless-kv-compression cpu"),
            "{align_err}"
        );

        let short_codec_err = preflight_structured_split(
            sm103,
            PartitionRequest::Codec,
            128,
            16,
            |groups, _params| {
                groups[0] = make_sm(4, 4);
                groups[1] = make_sm(144, 16);
                0
            },
            |status| {
                if status == 0 {
                    Ok(())
                } else {
                    Err(invalid("split err"))
                }
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            short_codec_err.contains("--lossless-kv-compression cpu"),
            "{short_codec_err}"
        );

        // Count-based preflight on GB10 (48 SMs): 2-way (40+8) and 3-way (32+16) initial splits
        // pass when remainder covers reserved_sms, and fail closed when min_compute_sms exceeds
        // the aligned compute target.
        let gb10 = DevSmResource {
            sm_count: 48,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        preflight_count_split(gb10, PartitionRequest::Codec, 0, 4, |_fl, target| {
            Ok((1, make_sm(target, 2), make_sm(48 - target, 2)))
        })
        .unwrap();
        let three_way = PartitionRequest::WorkerAndCodec(NonZeroU32::new(8).unwrap());
        preflight_count_split(gb10, three_way, 32, 4, |_fl, target| {
            Ok((1, make_sm(target, 2), make_sm(48 - target, 2)))
        })
        .unwrap();
        let over_err =
            preflight_count_split(gb10, PartitionRequest::Codec, 44, 4, |_fl, target| {
                Ok((1, make_sm(target, 2), make_sm(48 - target, 2)))
            })
            .unwrap_err()
            .to_string();
        assert!(
            over_err.contains("--lossless-kv-compression cpu"),
            "{over_err}"
        );
    }

    #[test]
    fn poll_stream_drain_handles_delayed_completion_timeout_and_driver_errors() {
        // Delayed completion after NOT_READY polls succeeds.
        let mut polls = 0usize;
        poll_stream_drain(
            Duration::from_millis(200),
            || {
                polls += 1;
                if polls < 5 {
                    CUDA_ERROR_NOT_READY
                } else {
                    0
                }
            },
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(polls, 5);

        // Persistent NOT_READY past deadline returns ExecutionError::Drain and transitions to FailedDrain.
        let flag = AtomicU32::new(0);
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        unsafe {
            machine.start(|| Ok(())).unwrap();
            let err = machine
                .stop(|| {
                    poll_stream_drain(
                        Duration::from_millis(15),
                        || CUDA_ERROR_NOT_READY,
                        |_| unreachable!(),
                    )
                })
                .unwrap_err();
            assert!(
                matches!(err, Error::Execution(ExecutionError::Drain(_))),
                "expected Drain error, got {err:?}"
            );
            assert_eq!(machine.state(), WorkerState::FailedDrain);
            assert_eq!(flag.load(Ordering::Acquire), 1);
        }

        // Non-NOT_READY driver error returns ExecutionError::Drain immediately.
        let flag2 = AtomicU32::new(0);
        let mut machine2 = PersistentWorkerMachine::new((&flag2 as *const AtomicU32) as usize);
        unsafe {
            machine2.start(|| Ok(())).unwrap();
            let err = machine2
                .stop(|| {
                    poll_stream_drain(
                        Duration::from_secs(5),
                        || 700,
                        |status| Err(invalid(format!("driver error {status}"))),
                    )
                })
                .unwrap_err();
            assert!(
                matches!(err, Error::Execution(ExecutionError::Drain(_))),
                "expected Drain error, got {err:?}"
            );
            assert_eq!(machine2.state(), WorkerState::FailedDrain);
        }
    }

    #[test]
    fn lock_free_read_mapped_counters_enforces_bounds_alignment_and_values() {
        let counters = [
            AtomicU64::new(10),
            AtomicU64::new(2048),
            AtomicU64::new(3),
            AtomicU64::new(7),
            AtomicU64::new((5u64 << 32) | 42),
            AtomicU64::new(950),
            AtomicU64::new(50),
            AtomicU64::new(18),
        ];
        let base = counters.as_ptr() as usize;
        unsafe {
            assert_eq!(
                read_mapped_counters(base, counters.len()),
                vec![10, 2048, 3, 7, (5u64 << 32) | 42, 950, 50, 18]
            );
            assert_eq!(read_mapped_counters(base, 3), vec![10, 2048, 3]);
            // Zero count, null address, unaligned address, and overflow all return empty safely.
            assert!(read_mapped_counters(base, 0).is_empty());
            assert!(read_mapped_counters(0, 4).is_empty());
            assert!(read_mapped_counters(base + 1, 1).is_empty());
            assert!(read_mapped_counters(usize::MAX - 7, 2).is_empty());
        }

        // Concurrent atomic store is observed without any lock or GPU sync.
        counters[0].store(99, Ordering::Release);
        counters[5].store(1024, Ordering::Release);
        unsafe {
            let read = read_mapped_counters(base, counters.len());
            assert_eq!(read[0], 99);
            assert_eq!(read[5], 1024);
        }
    }

    #[test]
    fn stop_hook_publishes_draining_before_stream_sync() {
        let flag = AtomicU32::new(0);
        let observed = AtomicU8::new(WorkerState::Idle.to_u8());
        let mut machine = PersistentWorkerMachine::new((&flag as *const AtomicU32) as usize);
        unsafe {
            machine.start(|| Ok(())).unwrap();
            observed.store(machine.state().to_u8(), Ordering::Release);
            assert_eq!(
                WorkerState::from_u8(observed.load(Ordering::Acquire)),
                WorkerState::Running
            );
            machine
                .stop_with_hook(
                    || observed.store(WorkerState::Draining.to_u8(), Ordering::Release),
                    || {
                        assert_eq!(
                            WorkerState::from_u8(observed.load(Ordering::Acquire)),
                            WorkerState::Draining
                        );
                        assert_eq!(flag.load(Ordering::Acquire), 1);
                        Ok(())
                    },
                )
                .unwrap();
            observed.store(machine.state().to_u8(), Ordering::Release);
            assert_eq!(
                WorkerState::from_u8(observed.load(Ordering::Acquire)),
                WorkerState::Stopped
            );
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU supporting Green Contexts"]
    fn cuda_green_context_persistent_worker_runs_concurrently_with_cooperative_compute_and_drains_cleanly()
     {
        use super::super::NativeResources;
        use super::super::format::{
            Allocation, Context, Core, Function, Graph, Memory, Module, Reservation,
        };
        use super::super::protobuf::wire;
        use prost::Message;
        use std::collections::HashMap;
        use std::time::{Duration, Instant};

        let driver = Driver::load().unwrap();
        let (major, minor, total_sms, max_smem_per_sm, max_smem_optin) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, device),
                    )
                    .unwrap();
                val
            };
            (attr(75), attr(76), attr(16), attr(81), attr(97))
        };
        let device_va = 0x800_0000_0000u64;
        let host_va = 0xc00_0000_0000u64;
        assert!(
            driver.green_ctx.is_some(),
            "GPU driver must support Green Contexts"
        );
        assert!(total_sms >= 16, "test requires >= 16 SMs, got {total_sms}");
        let one_block_smem = ((max_smem_per_sm as u32) / 2 + 4096).min(max_smem_optin as u32);

        let cu_source = r#"
extern "C" __global__ void worker_spin(const unsigned int* stop_flag, unsigned long long* metrics) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) {
                break;
            }
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}

extern "C" __global__ void coop_all_sms(int* state, int step) {
    extern __shared__ unsigned int dyn_smem[];
    if (threadIdx.x == 0) {
        const unsigned int n = gridDim.x;
        const unsigned int b = blockIdx.x;
        dyn_smem[0] = b;
        state[4 + b] = step * 1000 + static_cast<int>(dyn_smem[0]);
        __threadfence();
        unsigned int prev = 0;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(state) : "memory");
        (void)prev;
        while (true) {
            unsigned int count = 0;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(count) : "l"(state) : "memory");
            if (count >= n) {
                break;
            }
            asm volatile("nanosleep.u32 50;");
        }
        const int neighbor = state[4 + (n - 1u - b)];
        state[256 + b] = neighbor + 7;
        if (b == 0u) {
            state[2] = static_cast<int>(n);
        }
    }
}

extern "C" __global__ void cluster_2cta(int* out) {
    if (threadIdx.x == 0) {
        asm volatile("barrier.cluster.arrive.aligned;");
        asm volatile("barrier.cluster.wait.aligned;");
        unsigned int rank = 0;
        unsigned int nrank = 0;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
        asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(nrank));
        const unsigned int b = blockIdx.x;
        out[2 * b] = static_cast<int>(nrank);
        out[2 * b + 1] = static_cast<int>(rank);
    }
}
"#;
        let unique = format!(
            "flare-worker-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        std::fs::write(&cu_path, cu_source).unwrap();

        let nvcc = if std::path::Path::new("/usr/local/cuda-13.2/bin/nvcc").exists() {
            "/usr/local/cuda-13.2/bin/nvcc"
        } else {
            "nvcc"
        };
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let compiled = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc for CUDA test kernel");
        assert!(
            compiled.status.success(),
            "nvcc failed ({}): {}",
            compiled.status,
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let encode_record = |msg_bytes: Vec<u8>, out: &mut Vec<u8>| {
            out.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&msg_bytes);
        };
        let ptr_blob = |allocation: &str, offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: allocation.into(),
                    offset,
                }),
                kind: wire::RelocationKind::Pointer as i32,
            }],
        };

        let mut worker_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![1, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![ptr_blob("worker_ctrl", 0), ptr_blob("worker_ctrl", 64)],
                    attributes: vec![],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut worker_records,
        );

        let step_val: i32 = 17;
        let mut coop_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Memset(wire::Memset {
                    destination: Some(wire::Reference {
                        allocation: "compute_state".into(),
                        offset: 0,
                    }),
                    pitch: 4096,
                    value: 0,
                    element_size: 4,
                    width: 1024,
                    height: 1,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 1,
                    // Intentionally request full-device SMs so prepare_graphs proves clamping
                    // down to the complementary compute green context's SM count.
                    grid: vec![total_sms as u32, 1, 1],
                    block: vec![256, 1, 1],
                    shared: one_block_smem,
                    arguments: vec![
                        ptr_blob("compute_state", 0),
                        wire::Blob {
                            data: step_val.to_le_bytes().to_vec(),
                            relocations: vec![],
                        },
                    ],
                    attributes: vec![wire::Attribute {
                        id: 2,
                        value: Some(wire::Blob {
                            data: {
                                let mut bytes = vec![0u8; 64];
                                bytes[0] = 1;
                                bytes
                            },
                            relocations: vec![],
                        }),
                    }],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Edge {
                source: 0,
                destination: 1,
                data: vec![0; 8],
            }
            .encode_to_vec(),
            &mut coop_records,
        );

        let cluster_grid: u32 = 16;
        let mut cluster_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 2,
                    grid: vec![cluster_grid, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![ptr_blob("compute_state", 8192)],
                    attributes: vec![wire::Attribute {
                        // CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4, clusterDim = (2, 1, 1)
                        id: 4,
                        value: Some(wire::Blob {
                            data: {
                                let mut bytes = vec![0u8; 64];
                                bytes[0..4].copy_from_slice(&2u32.to_le_bytes());
                                bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
                                bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
                                bytes
                            },
                            relocations: vec![],
                        }),
                    }],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut cluster_records,
        );

        let mut blobs = HashMap::new();
        blobs.insert("worker_test.cubin".to_string(), cubin_bytes);
        blobs.insert("graph_worker".to_string(), worker_records);
        blobs.insert("graph_coop".to_string(), coop_records);
        blobs.insert("graph_cluster".to_string(), cluster_records);
        let files = TestFiles(blobs);

        let build_core = || Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: vec![
                Allocation {
                    name: "worker_ctrl".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(host_va),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "compute_state".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(device_va),
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            modules: vec![Module {
                name: "worker_mod".into(),
                file: "worker_test.cubin".into(),
                globals: vec![],
            }],
            functions: vec![
                Function {
                    id: 0,
                    module: "worker_mod".into(),
                    symbol: "worker_spin".into(),
                    parameter_sizes: vec![8, 8],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "worker_mod".into(),
                    symbol: "coop_all_sms".into(),
                    parameter_sizes: vec![8, 4],
                    attributes: vec![],
                },
                Function {
                    id: 2,
                    module: "worker_mod".into(),
                    symbol: "cluster_2cta".into(),
                    parameter_sizes: vec![8],
                    attributes: vec![],
                },
            ],
            graphs: vec![
                Graph {
                    name: "worker_spin".into(),
                    flags: 0,
                    resource: "graph_worker".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "coop_step".into(),
                    flags: 0,
                    resource: "graph_coop".into(),
                    node_count: 2,
                    edge_count: 1,
                    functions: vec![1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "cluster_step".into(),
                    flags: 0,
                    resource: "graph_cluster".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![2],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
            ],
            // Reserve 512 MiB so CUDA honors the high fixed virtual address outside the small-VMM
            // slab and va_guard's upper bookend lands outside the 512 MiB CUDA VMM granule.
            reservations: vec![Reservation {
                address: device_va,
                nbytes: 512 << 20,
            }],
            execution: Some(wire::Execution {
                abi_version: 5,
                persistent_workers: vec![wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_spin".into(),
                    stop_flag: Some(wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            // Exercise PyTorch's cuCtxGetFlags() value (CU_CTX_MAP_HOST = 0x08), which
            // cuDevicePrimaryCtxSetFlags_v2 rejects unless masked.
            context: Context { flags: 0x08, ..Context::default() },
            events: vec![],
        };

        for round in 0..2 {
            let mut owner =
                unsafe { NativeResources::load_prepared(&files, build_core(), 0).unwrap() };
            let partition = owner.green_partition.as_ref().unwrap();
            let worker_sms = partition.worker_sm_count;
            let compute_sms = partition.compute_sm_count;
            let compute_align = partition.compute_coscheduled_alignment;
            assert!(worker_sms >= 8, "worker SM count {worker_sms}");
            assert!(
                compute_align >= if major >= 9 { 8 } else { 2 },
                "compute green context lost co-scheduled alignment: {compute_align}"
            );
            assert_eq!(
                compute_sms,
                total_sms as u32 - worker_sms,
                "structured compute group with backfill must retain all remaining SMs: worker={worker_sms} compute={compute_sms} total={total_sms}"
            );
            eprintln!(
                "round={round} total_sms={total_sms} worker_sms={worker_sms} compute_sms={compute_sms} compute_coscheduled_alignment={compute_align}"
            );

            assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Idle));
            owner.start_persistent_worker().unwrap();
            owner.start_persistent_worker().unwrap();
            assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Running));

            let deadline = Instant::now() + Duration::from_secs(2);
            let counters_before = loop {
                let counters = read_test_counters(&owner);
                if counters[0] > 0 {
                    break counters[0];
                }
                assert!(
                    Instant::now() < deadline,
                    "persistent worker did not increment mapped-host counter in time"
                );
                std::thread::yield_now();
            };

            assert!(
                owner.download("compute_state").is_err(),
                "primary context download must refuse while persistent worker is running"
            );

            let coop_idx = owner
                .names
                .iter()
                .position(|name| name == "coop_step")
                .unwrap();
            let coop_graph = owner.executables[coop_idx] as usize;
            let compute_addr = owner.allocation("compute_state").unwrap().address;
            // Retain Stream and PinnedHost until after stop_persistent_worker(): cuMemFreeHost
            // synchronizes device work and must run only after the persistent worker drains,
            // matching GraphExecutor::close().
            let stream = crate::cuda::Stream::open(owner.execution_context() as usize, 0).unwrap();
            let mut host_buf = stream.host_buffer(4096).unwrap();
            for iter in 0..20 {
                host_buf.bytes_mut().fill(0);
                stream.launch(coop_graph).unwrap();
                unsafe {
                    stream.download(&host_buf, compute_addr, 4096).unwrap();
                }
                stream.synchronize().unwrap();
                let words: Vec<i32> = host_buf
                    .bytes()
                    .chunks_exact(4)
                    .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    words[2], compute_sms as i32,
                    "round={round} iter={iter}: expected clamped cooperative grid {compute_sms}, got {}",
                    words[2]
                );
                for b in 0..compute_sms as usize {
                    let expected_mirror =
                        step_val * 1000 + (compute_sms as usize - 1 - b) as i32 + 7;
                    assert_eq!(
                        words[256 + b],
                        expected_mirror,
                        "round={round} iter={iter} cta={b}: barrier/mirror mismatch"
                    );
                }
            }

            let cluster_idx = owner
                .names
                .iter()
                .position(|name| name == "cluster_step")
                .unwrap();
            let cluster_graph = owner.executables[cluster_idx] as usize;
            host_buf.bytes_mut().fill(0);
            stream.launch(cluster_graph).unwrap();
            unsafe {
                stream
                    .download(&host_buf, compute_addr + 8192, (cluster_grid as usize) * 8)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let cluster_words: Vec<i32> = host_buf.bytes()[..(cluster_grid as usize) * 8]
                .chunks_exact(4)
                .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            for b in 0..cluster_grid as usize {
                assert_eq!(
                    cluster_words[2 * b], 2,
                    "round={round} cta={b}: expected 2-CTA cluster_nctarank"
                );
                assert_eq!(
                    cluster_words[2 * b + 1],
                    (b % 2) as i32,
                    "round={round} cta={b}: unexpected cluster_ctarank"
                );
            }

            let counters_after_compute = read_test_counters(&owner);
            assert!(
                counters_after_compute[0] > counters_before,
                "worker counter did not advance during concurrent cooperative launches ({} <= {counters_before})",
                counters_after_compute[0]
            );

            owner.stop_persistent_worker().unwrap();
            owner.stop_persistent_worker().unwrap();
            assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Stopped));
            let final_counters = read_test_counters(&owner);
            assert_eq!(final_counters[1], 1, "worker exit sentinel not set");

            drop(host_buf);
            drop(stream);

            let downloaded = owner.download("compute_state").unwrap();
            let observed_grid = i32::from_le_bytes(downloaded[8..12].try_into().unwrap());
            assert_eq!(observed_grid, compute_sms as i32);

            let _ = &mut owner;
            drop(owner);
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU supporting Green Contexts"]
    fn cuda_graph_executor_starts_worker_after_startup_tuning_and_drains_on_close() {
        use std::collections::HashMap;
        use std::process::Command;
        use std::time::{Duration, Instant};

        use prost::Message;

        use super::super::driver::Driver;
        use super::super::format::{Allocation, Context, Core, Function, Graph, Memory, Module, Reservation};
        use super::super::protobuf::wire;
        use super::super::NativeResources;
        use crate::execution::GraphExecutor;

        let driver = Driver::load().unwrap();
        let (major, minor, total_sms) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut val, code, device))
                    .unwrap();
                val
            };
            (attr(75), attr(76), attr(16))
        };
        assert!(driver.green_ctx.is_some());
        assert!(total_sms >= 16);

        let cu_source = r#"
extern "C" __global__ void worker_spin(const unsigned int* stop_flag, unsigned long long* metrics) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) break;
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}

extern "C" __global__ void tuning_verify_worker_idle(const unsigned long long* metrics, int* out_val, int* status) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long m = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(m) : "l"(metrics) : "memory");
        *out_val = 42;
        *status = (m == 0ULL) ? 0 : 1;
    }
}

extern "C" __global__ void step_emit_completion(
    const int* frame_index,
    const long long* submission_seq,
    const int* tuned_val,
    long long* completion_records
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int frame = frame_index[0];
        const long long seq = submission_seq[0];
        const long long tok = static_cast<long long>(*tuned_val);
        // Completion record stride for completion_token_capacity=8 is 24 i64 words per row (8 base + 8 vector hdr + 8 tokens).
        long long* row = completion_records + frame * 24;
        row[0] = 1;   // generation
        row[1] = seq; // submission_sequence
        row[2] = 1;   // consumed_tokens
        row[3] = 1;   // generated_tokens
        row[4] = tok; // token_id
        row[5] = 1;   // status = active
        row[6] = 0;   // error_code
        row[7] = 0;   // reserved
        row[8] = 1;   // emitted_count
        row[9] = 0;   // offered_drafts
        row[10] = 0;  // accepted_drafts
        row[11] = 0;  // copy_offered_mask
        row[12] = 0;  // model_reserved
        row[13] = 0;  // draft_cache_consumed
        row[14] = 0;
        row[15] = 1;  // verification_width
        row[16] = tok;
        for (int i = 17; i < 24; ++i) {
            row[i] = -1;
        }
    }
}
"#;
        let stamp = format!(
            "flare_pw_exec_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(stamp);
        std::fs::create_dir_all(&dir).unwrap();
        let cu_path = dir.join("exec_test.cu");
        let cubin_path = dir.join("exec_test.cubin");
        std::fs::write(&cu_path, cu_source).unwrap();
        let nvcc = if std::path::Path::new("/usr/local/cuda-13.2/bin/nvcc").exists() {
            "/usr/local/cuda-13.2/bin/nvcc"
        } else if std::path::Path::new("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc"
        } else {
            "nvcc"
        };
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let output = Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("nvcc must be installed to compile CUDA test kernel");
        assert!(
            output.status.success(),
            "nvcc failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        fn encode_record(bytes: Vec<u8>, out: &mut Vec<u8>) {
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        fn ptr_blob(allocation: &str, offset: u64) -> wire::Blob {
            wire::Blob {
                data: vec![0u8; 8],
                relocations: vec![wire::Relocation {
                    offset: 0,
                    target: Some(wire::Reference {
                        allocation: allocation.into(),
                        offset,
                    }),
                    kind: 0,
                }],
            }
        }

        let mut worker_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![1, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![ptr_blob("worker_ctrl", 0), ptr_blob("worker_ctrl", 64)],
                    attributes: vec![],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut worker_records,
        );

        let mut tuning_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 1,
                    grid: vec![1, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![
                        ptr_blob("worker_ctrl", 64),
                        ptr_blob("io_buf", 512),
                        ptr_blob("io_buf", 768),
                    ],
                    attributes: vec![],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut tuning_records,
        );

        let mut decode_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 2,
                    grid: vec![1, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![
                        ptr_blob("io_buf", 0),
                        ptr_blob("io_buf", 64),
                        ptr_blob("io_buf", 512),
                        ptr_blob("io_buf", 1024),
                    ],
                    attributes: vec![],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut decode_records,
        );

        let mut blobs = HashMap::new();
        blobs.insert("exec_test.cubin".to_string(), cubin_bytes);
        blobs.insert("g_worker".to_string(), worker_records);
        blobs.insert("g_tune".to_string(), tuning_records);
        blobs.insert("g_decode".to_string(), decode_records);
        let files = TestFiles(blobs);

        let device_va = 0x800_0000_0000u64;
        let host_va = 0xc00_0000_0000u64;
        let buf = |name: &str, alloc: &str, offset: u64, nbytes: u64, dtype: &str, shape: Vec<u64>, strides: Vec<u64>| wire::Buffer {
            name: name.into(),
            reference: Some(wire::Reference { allocation: alloc.into(), offset }),
            nbytes,
            dtype: dtype.into(),
            shape,
            strides,
        };

        let core = Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: vec![
                Allocation {
                    name: "worker_ctrl".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(host_va),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "io_buf".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(device_va),
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            modules: vec![Module {
                name: "exec_mod".into(),
                file: "exec_test.cubin".into(),
                globals: vec![],
            }],
            functions: vec![
                Function { id: 0, module: "exec_mod".into(), symbol: "worker_spin".into(), parameter_sizes: vec![8, 8], attributes: vec![] },
                Function { id: 1, module: "exec_mod".into(), symbol: "tuning_verify_worker_idle".into(), parameter_sizes: vec![8, 8, 8], attributes: vec![] },
                Function { id: 2, module: "exec_mod".into(), symbol: "step_emit_completion".into(), parameter_sizes: vec![8, 8, 8, 8], attributes: vec![] },
            ],
            graphs: vec![
                Graph { name: "worker_spin".into(), flags: 0, resource: "g_worker".into(), node_count: 1, edge_count: 0, functions: vec![0], min_compute_sms: 0, max_cluster_size: 0 },
                Graph { name: "startup_tune".into(), flags: 0, resource: "g_tune".into(), node_count: 1, edge_count: 0, functions: vec![1], min_compute_sms: 0, max_cluster_size: 0 },
                Graph { name: "decode_b1".into(), flags: 0, resource: "g_decode".into(), node_count: 1, edge_count: 0, functions: vec![2], min_compute_sms: 0, max_cluster_size: 0 },
            ],
            // Reserve 512 MiB so CUDA honors the high fixed virtual address outside the small-VMM
            // slab and va_guard's upper bookend lands outside the 512 MiB CUDA VMM granule.
            reservations: vec![Reservation { address: device_va, nbytes: 512 << 20 }],
            execution: Some(wire::Execution {
                abi_version: 5,
                max_active: 1,
                input_frame_bytes: 64,
                completion_token_capacity: 8,
                buffers: vec![
                    buf("frame_index", "io_buf", 0, 4, "int32", vec![1], vec![1]),
                    buf("submission_sequence", "io_buf", 64, 8, "int64", vec![1], vec![1]),
                    buf("tuned_val", "io_buf", 512, 4, "int32", vec![1], vec![1]),
                    buf("tuning_status", "io_buf", 768, 4, "int32", vec![1], vec![1]),
                    buf("completion_records", "io_buf", 1024, 2 * 24 * 8, "int64", vec![2, 1, 24], vec![24, 24, 1]),
                    buf("worker_ctrl", "worker_ctrl", 0, 128, "uint8", vec![128], vec![1]),
                ],
                graphs: vec![wire::ExecutionGraph {
                    name: "decode_b1".into(),
                    kind: "decode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: 1,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    estimated_duration_ns: 1000,
                    input_bindings: vec![
                        wire::InputBinding { buffer_name: "frame_index".into(), host_offset: 0, nbytes: 4 },
                        wire::InputBinding { buffer_name: "submission_sequence".into(), host_offset: 8, nbytes: 8 },
                    ],
                    tuned_bindings: vec![wire::TunedBinding {
                        buffer: "tuned_val".into(),
                        tuning_graph: "startup_tune".into(),
                    }],
                    ..Default::default()
                }],
                tuning_graphs: vec![wire::TuningGraph {
                    name: "startup_tune".into(),
                    outputs: vec!["tuned_val".into()],
                    status_buffer: "tuning_status".into(),
                }],
                persistent_workers: vec![wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_spin".into(),
                    stop_flag: Some(wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            // Exercise PyTorch's cuCtxGetFlags() value (CU_CTX_MAP_HOST = 0x08), which
            // cuDevicePrimaryCtxSetFlags_v2 rejects unless masked, and verify both automatic
            // ELF64 CU_LIMIT_STACK_SIZE lowering (4096 -> 32 B for 0-stack test kernels) and
            // verbatim propagation of non-stack limits (CU_LIMIT_PRINTF_FIFO_SIZE) into both
            // Green Contexts.
            context: Context {
                flags: 0x08,
                cache: 0,
                limits: vec![[0, 4096], [1, 2_097_152]],
            },
            events: vec![],
        };

        let owner = unsafe { NativeResources::load_prepared(&files, core, 0).unwrap() };
        assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Idle));
        let partition = owner.green_partition.as_ref().unwrap();
        let worker_stack_limit =
            unsafe { query_context_limit(&driver, partition.worker_context, 0) };
        let compute_stack_limit =
            unsafe { query_context_limit(&driver, partition.compute_context, 0) };
        assert_eq!(
            worker_stack_limit, 32,
            "worker Green Context did not receive automatically sized CU_LIMIT_STACK_SIZE"
        );
        assert_eq!(
            compute_stack_limit, 32,
            "compute Green Context did not receive automatically sized CU_LIMIT_STACK_SIZE"
        );
        let worker_printf_limit =
            unsafe { query_context_limit(&driver, partition.worker_context, 1) };
        let compute_printf_limit =
            unsafe { query_context_limit(&driver, partition.compute_context, 1) };
        assert_eq!(
            worker_printf_limit, 2_097_152,
            "worker Green Context did not receive recorded CU_LIMIT_PRINTF_FIFO_SIZE"
        );
        assert_eq!(
            compute_printf_limit, 2_097_152,
            "compute Green Context did not receive recorded CU_LIMIT_PRINTF_FIFO_SIZE"
        );

        let manifest = owner.execution_manifest().unwrap();
        let mut executor = unsafe { GraphExecutor::new(manifest).unwrap() };
        // Startup tuning graph verified worker counter[0] == 0 before finish_startup() launched the worker.
        assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Running));

        let deadline = Instant::now() + Duration::from_secs(2);
        let counters_before = loop {
            let c = read_test_counters(&owner);
            if c[0] > 0 {
                break c[0];
            }
            assert!(Instant::now() < deadline, "worker counter did not advance after GraphExecutor::new");
            std::thread::yield_now();
        };

        for step in 0..5u64 {
            let fence = executor.submit(0, &[], false).unwrap().expect("expected submission fence");
            let poll_deadline = Instant::now() + Duration::from_secs(2);
            let done = loop {
                if let Some(c) = executor.poll().unwrap() {
                    break c;
                }
                assert!(Instant::now() < poll_deadline, "GraphExecutor step {step} timed out");
                std::thread::yield_now();
            };
            assert_eq!(done.fence, fence);
            assert_eq!(done.records[0].token_id, 42, "startup tuning output must be visible to serving graph");
        }

        let counters_after = read_test_counters(&owner);
        assert!(
            counters_after[0] > counters_before,
            "worker did not continue running during GraphExecutor submits ({} <= {counters_before})",
            counters_after[0]
        );

        let shutdown = executor.close();
        assert!(shutdown.drained, "GraphExecutor::close must drain streams and persistent worker");
        assert!(shutdown.error.is_none(), "unexpected shutdown error: {:?}", shutdown.error);
        assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Stopped));
        assert_eq!(read_test_counters(&owner)[1], 1, "worker exit sentinel not set");
        drop(executor);
        drop(owner);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU supporting Green Contexts"]
    fn cuda_persistent_worker_drain_timeout_transitions_to_failed_drain() {
        use std::collections::HashMap;
        use std::process::Command;

        use prost::Message;

        use super::super::NativeResources;
        use super::super::format::{
            Allocation, Context, Core, Function, Graph, Memory, Module, Reservation,
        };
        use super::super::protobuf::wire;

        let driver = Arc::new(Driver::load().unwrap());
        let (major, minor, total_sms) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut val, code, device))
                    .unwrap();
                val
            };
            (attr(75), attr(76), attr(16))
        };
        assert!(driver.green_ctx.is_some());
        assert!(total_sms >= 16);

        let cu_source = r#"
extern "C" __global__ void worker_ignore_stop(
    const unsigned int* release_flag,
    unsigned long long* heartbeat
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int rel = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(rel) : "l"(release_flag) : "memory");
            if (rel != 0u) break;
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(heartbeat), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
    }
}
"#;
        let unique = format!(
            "flare-worker-timeout-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        std::fs::write(&cu_path, cu_source).unwrap();
        let nvcc = if std::path::Path::new("/usr/local/cuda-13.2/bin/nvcc").exists() {
            "/usr/local/cuda-13.2/bin/nvcc"
        } else if std::path::Path::new("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc"
        } else {
            "nvcc"
        };
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let compiled = Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc for timeout test kernel");
        assert!(
            compiled.status.success(),
            "nvcc failed: {}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let ptr_blob = |allocation: &str, offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: allocation.into(),
                    offset,
                }),
                kind: wire::RelocationKind::Pointer as i32,
            }],
        };
        let mut worker_records = Vec::new();
        let node_bytes = wire::Node {
            operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                function: 0,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                // Deliberately wait on offset 4 (`release_flag`) while stop_flag is at offset 0.
                arguments: vec![ptr_blob("worker_ctrl", 4), ptr_blob("worker_ctrl", 64)],
                attributes: vec![],
                cooperative_grid_policy: 0,
            })),
        }
        .encode_to_vec();
        worker_records.extend_from_slice(&(node_bytes.len() as u32).to_le_bytes());
        worker_records.extend_from_slice(&node_bytes);

        let mut blobs = HashMap::new();
        blobs.insert("timeout_test.cubin".to_string(), cubin_bytes);
        blobs.insert("g_worker".to_string(), worker_records);
        let files = TestFiles(blobs);

        let device_va = 0x800_0000_0000u64;
        let host_va = 0xc00_0000_0000u64;
        let core = Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: vec![Allocation {
                name: "worker_ctrl".into(),
                nbytes: 2 << 20,
                alignment: 2 << 20,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(host_va),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            modules: vec![Module {
                name: "timeout_mod".into(),
                file: "timeout_test.cubin".into(),
                globals: vec![],
            }],
            functions: vec![Function {
                id: 0,
                module: "timeout_mod".into(),
                symbol: "worker_ignore_stop".into(),
                parameter_sizes: vec![8, 8],
                attributes: vec![],
            }],
            graphs: vec![Graph {
                name: "worker_stuck".into(),
                flags: 0,
                resource: "g_worker".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            // Reserve 512 MiB so CUDA honors the high fixed virtual address outside the small-VMM
            // slab and va_guard's upper bookend lands outside the 512 MiB CUDA VMM granule.
            reservations: vec![Reservation {
                address: device_va,
                nbytes: 512 << 20,
            }],
            execution: Some(wire::Execution {
                abi_version: 5,
                persistent_workers: vec![wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_stuck".into(),
                    stop_flag: Some(wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            context: Context {
                flags: 0x08,
                ..Context::default()
            },
            events: vec![],
        };

        let owner = unsafe { NativeResources::load_prepared(&files, core, 0).unwrap() };
        let ctrl_base = owner.allocation("worker_ctrl").unwrap().address;
        let worker_idx = owner
            .names
            .iter()
            .position(|name| name == "worker_stuck")
            .unwrap();
        let partition = owner.green_partition.as_ref().unwrap();
        let timed_worker = PersistentWorkerRuntime::new_with_timeout(
            "worker_stuck".into(),
            partition.worker_sm_count,
            driver.clone(),
            partition.worker_context,
            partition.worker_stream,
            owner.executables[worker_idx],
            ctrl_base,
            0,
            0,
            Duration::from_millis(50),
        );

        timed_worker.start().unwrap();
        assert_eq!(timed_worker.state(), WorkerState::Running);

        let wait_start = Instant::now() + Duration::from_secs(2);
        loop {
            if read_test_counters(&owner)[0] > 0 {
                break;
            }
            assert!(
                Instant::now() < wait_start,
                "stuck worker did not start incrementing heartbeat"
            );
            std::thread::yield_now();
        }

        let err = timed_worker.stop().unwrap_err();
        assert!(
            matches!(err, Error::Execution(ExecutionError::Drain(_))),
            "expected ExecutionError::Drain on timeout, got {err:?}"
        );
        assert_eq!(timed_worker.state(), WorkerState::FailedDrain);
        // Stop flag was written before polling timed out.
        let stop_val = unsafe { AtomicU32::from_ptr(ctrl_base as *mut u32).load(Ordering::Acquire) };
        assert_eq!(stop_val, 1);
        // FailedDrain is sticky on subsequent stop/start calls.
        assert!(timed_worker.stop().is_err());
        assert!(timed_worker.start().is_err());

        // Release the test kernel cleanly and drain the stream before dropping `owner`.
        unsafe {
            AtomicU32::from_ptr((ctrl_base + 4) as *mut u32).store(1, Ordering::Release);
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(partition.worker_context))
                .unwrap();
            driver
                .check(
                    "cuStreamSynchronize",
                    (driver.stream_sync)(partition.worker_stream),
                )
                .unwrap();
        }
        drop(timed_worker);
        drop(owner);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU supporting Green Contexts and nvcc"]
    fn cuda_green_context_three_way_gpu_codec_runs_concurrently_with_persistent_worker_and_cooperative_compute()
    {
        use super::super::NativeResources;
        use super::super::format::{
            Allocation, Context, Core, Function, Graph, Memory, Module,
        };
        use super::super::protobuf::wire;
        use crate::offload::GpuRankCodec;
        use flare_selene::shared::{
            codec::{Encoding, Field, Plan},
            gpu_codec::{DeviceSpan, GpuPlan},
            wire::{PackedUnit, packed_unit::Representation},
        };
        use prost::Message;
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        let driver = Driver::load().unwrap();
        let (major, minor, total_sms, max_smem_per_sm, max_smem_optin, sm_resource) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, device),
                    )
                    .unwrap();
                val
            };
            let mut resource = DevResource::zeroed();
            let gc = driver.green_ctx.as_ref().unwrap();
            driver.check("cuDeviceGetDevResource(SM)",
                (gc.device_get_dev_resource)(device, &mut resource, CU_DEV_RESOURCE_TYPE_SM)).unwrap();
            (attr(75), attr(76), attr(16), attr(81), attr(97), resource.sm().unwrap())
        };
        assert!(total_sms >= 24, "3-way test requires >= 24 SMs, got {total_sms}");
        let one_block_smem = ((max_smem_per_sm as u32) / 2 + 4096).min(max_smem_optin as u32);

        let nvcc = ["/usr/local/cuda-13.2/bin/nvcc", "/opt/cuda/bin/nvcc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-3way-codec-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");

        // 1. Compile the real GPU KV codec kernel (ignition/preparation/kv_codec_gpu.cu).
        let codec_cu = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ignition/preparation/kv_codec_gpu.cu");
        let codec_cubin_path = std::env::temp_dir().join(format!("{unique}-codec.cubin"));
        let compiled_codec = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                codec_cu.to_str().unwrap(),
                "-o",
                codec_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc for kv_codec_gpu.cu");
        assert!(
            compiled_codec.status.success(),
            "nvcc failed on kv_codec_gpu.cu ({}): {}",
            compiled_codec.status,
            String::from_utf8_lossy(&compiled_codec.stderr)
        );
        let codec_cubin = std::fs::read(&codec_cubin_path).unwrap();
        let _ = std::fs::remove_file(&codec_cubin_path);

        // 2. Compile worker_spin + coop_all_sms test kernels.
        let cu_source = r#"
extern "C" __global__ void worker_spin(const unsigned int* stop_flag, unsigned long long* metrics) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) break;
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}

extern "C" __global__ void coop_all_sms(int* state, int step) {
    extern __shared__ unsigned int dyn_smem[];
    if (threadIdx.x == 0) {
        const unsigned int n = gridDim.x;
        const unsigned int b = blockIdx.x;
        dyn_smem[0] = b;
        state[4 + b] = step * 1000 + static_cast<int>(dyn_smem[0]);
        __threadfence();
        unsigned int prev = 0;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(state) : "memory");
        (void)prev;
        while (true) {
            unsigned int count = 0;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(count) : "l"(state) : "memory");
            if (count >= n) break;
            asm volatile("nanosleep.u32 50;");
        }
        const int neighbor = state[4 + (n - 1u - b)];
        state[256 + b] = neighbor + 7;
        if (b == 0u) state[2] = static_cast<int>(n);
    }
}
"#;
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        std::fs::write(&cu_path, cu_source).unwrap();
        let compiled = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc");
        assert!(
            compiled.status.success(),
            "nvcc failed ({}): {}",
            compiled.status,
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let encode_record = |msg_bytes: Vec<u8>, out: &mut Vec<u8>| {
            out.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&msg_bytes);
        };
        let ptr_blob = |allocation: &str, offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: allocation.into(),
                    offset,
                }),
                kind: wire::RelocationKind::Pointer as i32,
            }],
        };

        let mut worker_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![1, 1, 1],
                    block: vec![32, 1, 1],
                    shared: 0,
                    arguments: vec![ptr_blob("worker_ctrl", 0), ptr_blob("worker_ctrl", 64)],
                    attributes: vec![],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut worker_records,
        );
        let step_val: i32 = 23;
        let mut coop_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Memset(wire::Memset {
                    destination: Some(wire::Reference {
                        allocation: "compute_state".into(),
                        offset: 0,
                    }),
                    pitch: 4096,
                    value: 0,
                    element_size: 4,
                    width: 1024,
                    height: 1,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 1,
                    grid: vec![total_sms as u32, 1, 1],
                    block: vec![256, 1, 1],
                    shared: one_block_smem,
                    arguments: vec![
                        ptr_blob("compute_state", 0),
                        wire::Blob {
                            data: step_val.to_le_bytes().to_vec(),
                            relocations: vec![],
                        },
                    ],
                    attributes: vec![wire::Attribute {
                        id: 2,
                        value: Some(wire::Blob {
                            data: {
                                let mut bytes = vec![0u8; 64];
                                bytes[0] = 1;
                                bytes
                            },
                            relocations: vec![],
                        }),
                    }],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Edge {
                source: 0,
                destination: 1,
                data: vec![0; 8],
            }
            .encode_to_vec(),
            &mut coop_records,
        );

        let mut blobs = HashMap::new();
        blobs.insert("worker_test.cubin".to_string(), cubin_bytes);
        blobs.insert("graph_worker".to_string(), worker_records);
        blobs.insert("graph_coop".to_string(), coop_records);
        let files = TestFiles(blobs);

        let host_va = 0xc20_0000_0000u64;
        let core = Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            allocations: vec![
                Allocation {
                    name: "worker_ctrl".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(host_va),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "compute_state".into(),
                    nbytes: 2 << 20,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            modules: vec![Module {
                name: "worker_mod".into(),
                file: "worker_test.cubin".into(),
                globals: vec![],
            }],
            functions: vec![
                Function {
                    id: 0,
                    module: "worker_mod".into(),
                    symbol: "worker_spin".into(),
                    parameter_sizes: vec![8, 8],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "worker_mod".into(),
                    symbol: "coop_all_sms".into(),
                    parameter_sizes: vec![8, 4],
                    attributes: vec![],
                },
            ],
            events: vec![],
            graphs: vec![
                Graph {
                    name: "worker_loop".into(),
                    flags: 0,
                    resource: "graph_worker".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: [0].into_iter().collect(),
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "coop_step".into(),
                    flags: 0,
                    resource: "graph_coop".into(),
                    node_count: 2,
                    edge_count: 1,
                    functions: [1].into_iter().collect(),
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
            ],
            context: Context {
                flags: 0x08,
                cache: 0,
                limits: vec![[0, 4096]],
            },
            reservations: vec![],
            execution: Some(wire::Execution {
                abi_version: 5,
                persistent_workers: vec![wire::PersistentWorker {
                    graph: "worker_loop".into(),
                    worker_sm_count: 8,
                    stop_flag: Some(wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: Some(wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 64,
                    }),
                    metrics_count: 2,
                }],
                ..Default::default()
            }),
            external_extents: vec![],
        };

        let phase = crate::startup::StartupProgress::silent().phase("Load 3-way test", None);
        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        unsafe {
            owner.reserve(&core).unwrap();
            owner.allocate(&core, &phase).unwrap();
            owner.load_payload(&files, &core, &phase, 1).unwrap();
            owner
                .prepare_kernels_with_codec(
                    &files, &core, &phase, None, true, Some(&codec_cubin), None,
                )
                .unwrap();
            owner.prepare_graphs(&files, &core, &phase).unwrap();
        }
        let partition = owner.green_partition.as_ref().unwrap();
        assert!(partition.worker_sm_count >= 8);
        let alignment = sm_resource.sm_coscheduled_alignment.max(2);
        assert!(partition.codec_sm_count >= sm_resource.min_sm_partition_size.max(alignment));
        assert_eq!(partition.codec_sm_count % alignment, 0);
        assert!(partition.compute_sm_count > 0);
        assert!(
            partition.worker_sm_count + partition.codec_sm_count + partition.compute_sm_count
                <= total_sms as u32
        );
        assert_eq!(owner.offload_context(), partition.codec_context);
        assert_ne!(owner.offload_context(), owner.execution_context());
        assert_ne!(owner.offload_context(), owner.context);
        let applied = owner
            .applied_stack_limit
            .as_ref()
            .expect("3-way partition with bounded worker/compute/codec cubins must lower stack");
        assert_eq!(applied.recorded, 4096);
        assert_eq!(applied.target, 32);
        // Green Contexts share CU_LIMIT_STACK_SIZE with the primary context; all four contexts
        // must observe the unified lowered bound without codec_context clobbering back to 4096.
        assert_eq!(
            unsafe { query_context_limit(&driver, owner.context, 0) },
            32,
            "primary context did not keep lowered CU_LIMIT_STACK_SIZE"
        );
        assert_eq!(
            unsafe { query_context_limit(&driver, partition.worker_context, 0) },
            32,
            "worker Green Context did not receive lowered CU_LIMIT_STACK_SIZE"
        );
        assert_eq!(
            unsafe { query_context_limit(&driver, partition.compute_context, 0) },
            32,
            "compute Green Context did not receive lowered CU_LIMIT_STACK_SIZE"
        );
        assert_eq!(
            unsafe { query_context_limit(&driver, partition.codec_context, 0) },
            32,
            "codec Green Context did not receive lowered CU_LIMIT_STACK_SIZE"
        );

        // 3. Load GpuRankCodec on codec_context BEFORE starting the persistent worker (#698).
        let row_bytes = 16 * 65_536 + 65_536; // 16 FP32 128x128 matrices + 64 KiB BF16
        let page_bytes = 32_768; // one FP8_PAGE_512 page
        let page_plan = GpuPlan::from_plan(
            &Plan::new(
                page_bytes,
                &[Field {
                    offset: 0,
                    length: page_bytes,
                    encoding: Encoding::Fp8Page512,
                }],
            )
            .unwrap(),
        )
        .unwrap();
        let row_plan = GpuPlan::from_plan(
            &Plan::new(
                row_bytes,
                &[
                    Field {
                        offset: 0,
                        length: 16 * 65_536,
                        encoding: Encoding::Float32Matrix128,
                    },
                    Field {
                        offset: 16 * 65_536,
                        length: 65_536,
                        encoding: Encoding::Bfloat16,
                    },
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let codec_ctx = owner.offload_context() as usize;
        let compute_ctx = owner.execution_context() as usize;
        let codec_stream = crate::cuda::Stream::open_lowest_priority(codec_ctx, 0).unwrap();
        let codec_event = codec_stream.blocking_event().unwrap();
        let mut gpu_codec =
            GpuRankCodec::new(&page_plan, &row_plan, 4, &codec_cubin, &codec_stream, &codec_event)
                .unwrap();

        // Populate deterministic compressible FP32 + BF16 source buffer on device.
        let mut raw_row = vec![0u8; row_bytes];
        for (i, chunk) in raw_row[..16 * 65_536].chunks_exact_mut(4).enumerate() {
            let v = ((i % 128) as f32 * 0.001 + (i / 128) as f32 * 0.0001).to_bits();
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (i, chunk) in raw_row[16 * 65_536..].chunks_exact_mut(2).enumerate() {
            let v = 0x3c00u16.wrapping_add((i % 32) as u16);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let d_src = codec_stream.alloc_device(row_bytes).unwrap();
        let d_dst = codec_stream.alloc_device(row_bytes).unwrap();
        let mut h_io = codec_stream.host_buffer(row_bytes).unwrap();
        h_io.bytes_mut().copy_from_slice(&raw_row);
        unsafe {
            codec_stream
                .copy_htod_async(d_src.ptr(), h_io.address() as _, row_bytes)
                .unwrap();
        }
        codec_stream.synchronize().unwrap();

        // 4. Now start the persistent worker after cuModuleLoadData completed (#698).
        owner.start_persistent_worker().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while read_test_counters(&owner)[0] == 0 {
            assert!(Instant::now() < deadline, "persistent worker failed to start");
            std::thread::yield_now();
        }

        let coop_idx = owner
            .names
            .iter()
            .position(|name| name == "coop_step")
            .unwrap();
        let coop_graph = owner.executables[coop_idx] as usize;
        let compute_sms = partition.compute_sm_count;
        let compute_addr = owner.allocation("compute_state").unwrap().address;
        let compute_stream = crate::cuda::Stream::open(compute_ctx, 0).unwrap();
        let mut compute_host = compute_stream.host_buffer(4096).unwrap();

        // Measure baseline cooperative step rate without concurrent GPU codec.
        let t_base = Instant::now();
        for _ in 0..50 {
            compute_stream.launch(coop_graph).unwrap();
            compute_stream.synchronize().unwrap();
        }
        let base_us = t_base.elapsed().as_secs_f64() * 1e6 / 50.0;

        // 5. Run real GpuRankCodec encode+decode concurrently with full-grid cooperative compute
        //    and the resident persistent worker for 1 second.
        let stop_flag = AtomicBool::new(false);
        let coop_steps = AtomicU64::new(0);
        let codec_rounds = AtomicU64::new(0);
        let encoded_bytes_total = AtomicU64::new(0);
        let profile = [0x42u8; 32];

        let t_concurrent = Instant::now();
        std::thread::scope(|scope| {
            let stop_ref = &stop_flag;
            let coop_ref = &coop_steps;
            let compute_handle = scope.spawn(move || {
                while !stop_ref.load(Ordering::Relaxed) {
                    compute_stream.launch(coop_graph).unwrap();
                    compute_stream.synchronize().unwrap();
                    coop_ref.fetch_add(1, Ordering::Relaxed);
                }
                // Verify barrier correctness after hammering.
                compute_host.bytes_mut().fill(0);
                compute_stream.launch(coop_graph).unwrap();
                unsafe {
                    compute_stream
                        .download(&compute_host, compute_addr, 4096)
                        .unwrap();
                }
                compute_stream.synchronize().unwrap();
                let words: Vec<i32> = compute_host
                    .bytes()
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(words[2], compute_sms as i32);
                for b in 0..compute_sms as usize {
                    assert_eq!(
                        words[256 + b],
                        step_val * 1000 + (compute_sms as usize - 1 - b) as i32 + 7
                    );
                }
                (compute_stream, compute_host)
            });

            let codec_ref = &codec_rounds;
            let bytes_ref = &encoded_bytes_total;
            let src_ptr = d_src.ptr();
            let dst_ptr = d_dst.ptr();
            let codec_handle = scope.spawn(move || {
                let mut last_packet = Vec::new();
                let mut last_unit = PackedUnit::default();
                while !stop_ref.load(Ordering::Relaxed) {
                    let spans = [DeviceSpan {
                        device: src_ptr,
                        offset: 0,
                        length: row_bytes,
                    }];
                    let (unit, pkt) = gpu_codec
                        .encode_from_device_with(
                            &row_plan,
                            PackedUnit {
                                kind: 1,
                                logical_index: 0,
                                original_length: row_bytes as u64,
                                ..Default::default()
                            },
                            &profile,
                            &spans,
                            &codec_stream,
                            &codec_event,
                            |u, data| (u, data.to_vec()),
                        )
                        .unwrap();
                    assert_eq!(unit.representation, Representation::Packet as i32);
                    assert!(unit.stored_length < row_bytes as u64);
                    let dst_spans = [DeviceSpan {
                        device: dst_ptr,
                        offset: 0,
                        length: row_bytes,
                    }];
                    gpu_codec
                        .decode_to_device(
                            &row_plan,
                            &[pkt.as_slice()],
                            &dst_spans,
                            unit.stored_crc,
                            unit.original_crc,
                            &codec_stream,
                            &codec_event,
                        )
                        .unwrap();
                    bytes_ref.fetch_add(row_bytes as u64, Ordering::Relaxed);
                    codec_ref.fetch_add(1, Ordering::Relaxed);
                    last_packet = pkt;
                    last_unit = unit;
                }
                // Verify bit-exact decode result on host.
                h_io.bytes_mut().fill(0);
                unsafe {
                    codec_stream
                        .download(&h_io, dst_ptr as usize, row_bytes)
                        .unwrap();
                }
                codec_stream.synchronize().unwrap();
                assert_eq!(h_io.bytes(), raw_row.as_slice());
                (gpu_codec, codec_stream, codec_event, h_io, last_unit, last_packet)
            });

            std::thread::sleep(Duration::from_secs(1));
            stop_flag.store(true, Ordering::Relaxed);

            let (compute_stream, compute_host) = compute_handle.join().unwrap();
            let (gpu_codec, codec_stream, codec_event, h_io, last_unit, last_packet) =
                codec_handle.join().unwrap();

            let elapsed = t_concurrent.elapsed().as_secs_f64();
            let steps = coop_steps.load(Ordering::Relaxed);
            let rounds = codec_rounds.load(Ordering::Relaxed);
            let encode_mib_s =
                (encoded_bytes_total.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)) / elapsed;
            eprintln!(
                "3-way Green Context SM120 check: worker={} SMs, codec={} SMs, compute={} SMs | \
                 baseline_coop={base_us:.1} us | concurrent_coop={steps} ({:.1}/s) | \
                 gpu_codec_rounds={rounds} (encode+decode {:.1} MiB/s, ratio {:.2}x)",
                partition.worker_sm_count,
                partition.codec_sm_count,
                partition.compute_sm_count,
                steps as f64 / elapsed,
                encode_mib_s,
                row_bytes as f64 / last_packet.len().max(1) as f64,
            );
            assert!(steps >= 1000, "cooperative compute collapsed: only {steps} steps in {elapsed:.2}s");
            assert!(rounds >= 50, "GPU codec stalled: only {rounds} rounds in {elapsed:.2}s");
            assert!(last_unit.stored_length < row_bytes as u64);

            // Stop persistent worker BEFORE dropping CUDA host buffers / modules (matching teardown).
            owner.stop_persistent_worker().unwrap();
            assert_eq!(owner.persistent_worker_state(), Some(WorkerState::Stopped));
            drop((gpu_codec, d_src, d_dst, h_io, codec_event, codec_stream));
            drop((compute_host, compute_stream));
        });
        drop(owner);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU with Green Context support and nvcc"]
    fn cuda_two_way_codec_compute_partition_isolates_gpu_codec_without_persistent_worker() {
        use super::super::{
            NativeResources,
            format::{Allocation, Context, Core, Function, Graph, Memory, Module},
            protobuf::wire,
        };
        use crate::offload::GpuRankCodec;
        use flare_selene::shared::{
            codec::{Encoding, Field, Plan},
            gpu_codec::{DeviceSpan, GpuPlan},
            wire::{PackedUnit, packed_unit::Representation},
        };
        use prost::Message;
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        let driver = Driver::load().unwrap();
        let (major, minor, total_sms, max_smem_per_sm, max_smem_optin) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, device),
                    )
                    .unwrap();
                val
            };
            (attr(75), attr(76), attr(16), attr(81), attr(97))
        };
        assert!(driver.green_ctx.is_some());
        assert!(total_sms >= 16, "2-way codec test requires >= 16 SMs, got {total_sms}");
        let one_block_smem = ((max_smem_per_sm as u32) / 2 + 4096).min(max_smem_optin as u32);

        let nvcc = ["/usr/local/cuda-13.2/bin/nvcc", "/opt/cuda/bin/nvcc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-2way-codec-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");

        let codec_cu = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ignition/preparation/kv_codec_gpu.cu");
        let codec_cubin_path = std::env::temp_dir().join(format!("{unique}-codec.cubin"));
        let compiled_codec = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                codec_cu.to_str().unwrap(),
                "-o",
                codec_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc for kv_codec_gpu.cu");
        assert!(
            compiled_codec.status.success(),
            "nvcc failed on kv_codec_gpu.cu ({}): {}",
            compiled_codec.status,
            String::from_utf8_lossy(&compiled_codec.stderr)
        );
        let codec_cubin = std::fs::read(&codec_cubin_path).unwrap();
        let _ = std::fs::remove_file(&codec_cubin_path);

        let cu_source = r#"
extern "C" __global__ void coop_all_sms(int* state, int step) {
    extern __shared__ unsigned int dyn_smem[];
    if (threadIdx.x == 0) {
        const unsigned int n = gridDim.x;
        const unsigned int b = blockIdx.x;
        dyn_smem[0] = b;
        state[4 + b] = step * 1000 + static_cast<int>(dyn_smem[0]);
        __threadfence();
        unsigned int prev = 0;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(state) : "memory");
        (void)prev;
        while (true) {
            unsigned int count = 0;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(count) : "l"(state) : "memory");
            if (count >= n) break;
            asm volatile("nanosleep.u32 50;");
        }
        const int neighbor = state[4 + (n - 1u - b)];
        state[256 + b] = neighbor + 7;
        if (b == 0u) state[2] = static_cast<int>(n);
    }
}
"#;
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        std::fs::write(&cu_path, cu_source).unwrap();
        let compiled = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc");
        assert!(
            compiled.status.success(),
            "nvcc failed ({}): {}",
            compiled.status,
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let encode_record = |msg_bytes: Vec<u8>, out: &mut Vec<u8>| {
            out.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&msg_bytes);
        };
        let ptr_blob = |allocation: &str, offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: allocation.into(),
                    offset,
                }),
                kind: wire::RelocationKind::Pointer as i32,
            }],
        };

        let step_val: i32 = 31;
        let mut coop_records = Vec::new();
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Memset(wire::Memset {
                    destination: Some(wire::Reference {
                        allocation: "compute_state".into(),
                        offset: 0,
                    }),
                    pitch: 4096,
                    value: 0,
                    element_size: 4,
                    width: 1024,
                    height: 1,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![total_sms as u32, 1, 1],
                    block: vec![256, 1, 1],
                    shared: one_block_smem,
                    arguments: vec![
                        ptr_blob("compute_state", 0),
                        wire::Blob {
                            data: step_val.to_le_bytes().to_vec(),
                            relocations: vec![],
                        },
                    ],
                    attributes: vec![wire::Attribute {
                        id: 2,
                        value: Some(wire::Blob {
                            data: {
                                let mut bytes = vec![0u8; 64];
                                bytes[0] = 1;
                                bytes
                            },
                            relocations: vec![],
                        }),
                    }],
                    cooperative_grid_policy: 0,
                })),
            }
            .encode_to_vec(),
            &mut coop_records,
        );
        encode_record(
            wire::Edge {
                source: 0,
                destination: 1,
                data: vec![0; 8],
            }
            .encode_to_vec(),
            &mut coop_records,
        );

        let mut blobs = HashMap::new();
        blobs.insert("compute_test.cubin".to_string(), cubin_bytes);
        blobs.insert("graph_coop".to_string(), coop_records);
        let files = TestFiles(blobs);

        let build_core = |min_compute_sms: u32, max_cluster_size: u32| Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            allocations: vec![Allocation {
                name: "compute_state".into(),
                nbytes: 2 << 20,
                alignment: 2 << 20,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
            }],
            modules: vec![Module {
                name: "compute_mod".into(),
                file: "compute_test.cubin".into(),
                globals: vec![],
            }],
            functions: vec![Function {
                id: 0,
                module: "compute_mod".into(),
                symbol: "coop_all_sms".into(),
                parameter_sizes: vec![8, 4],
                attributes: vec![],
            }],
            events: vec![],
            graphs: vec![Graph {
                name: "coop_step".into(),
                flags: 0,
                resource: "graph_coop".into(),
                node_count: 2,
                edge_count: 1,
                functions: vec![0],
                min_compute_sms,
                max_cluster_size,
            }],
            context: Context {
                flags: 0x08,
                cache: 0,
                limits: vec![[0, 4096]],
            },
            reservations: vec![],
            execution: None,
            external_extents: vec![],
        };

        // 1. Declaring min_compute_sms above what the 2-way split leaves must fail closed.
        let oversized = build_core(total_sms as u32, 0);
        let phase_err = crate::startup::StartupProgress::silent().phase("Reject oversized", None);
        let mut oversized_owner =
            unsafe { NativeResources::initialize_with_options(&oversized, 0, true).unwrap() };
        unsafe {
            oversized_owner.reserve(&oversized).unwrap();
            oversized_owner.allocate(&oversized, &phase_err).unwrap();
            oversized_owner
                .load_payload(&files, &oversized, &phase_err, 1)
                .unwrap();
        }
        let err = unsafe {
            oversized_owner
                .prepare_kernels_with_codec(
                    &files,
                    &oversized,
                    &phase_err,
                    None,
                    true,
                    Some(&codec_cubin),
                    None,
                )
                .expect_err("min_compute_sms == total_sms must fail 2-way codec split")
        }
        .to_string();
        assert!(
            err.contains("--lossless-kv-compression cpu"),
            "unexpected 2-way rejection message: {err}"
        );
        drop(oversized_owner);

        // 2. Non-worker core with reserve_codec_partition=true builds a 2-way (codec, compute) split.
        let core = build_core(16, 8);
        let phase = crate::startup::StartupProgress::silent().phase("Load 2-way codec test", None);
        let mut owner =
            unsafe { NativeResources::initialize_with_options(&core, 0, true).unwrap() };
        unsafe {
            owner.reserve(&core).unwrap();
            owner.allocate(&core, &phase).unwrap();
            owner.load_payload(&files, &core, &phase, 1).unwrap();
            // Requesting a codec Green Context partition without supplying its cubin fails closed.
            let missing_codec_err = owner
                .prepare_kernels(&files, &core, &phase, None, true)
                .expect_err("codec partition without codec cubin must fail closed")
                .to_string();
            assert!(
                missing_codec_err.contains("codec cubin"),
                "unexpected missing codec cubin rejection: {missing_codec_err}"
            );
            owner
                .prepare_kernels_with_codec(
                    &files,
                    &core,
                    &phase,
                    None,
                    true,
                    Some(&codec_cubin),
                    None,
                )
                .unwrap();
            owner.prepare_graphs(&files, &core, &phase).unwrap();
        }
        let partition = owner.green_partition.as_ref().unwrap();
        assert_eq!(partition.worker_sm_count, 0);
        assert!(partition.worker_context.is_null());
        assert!(partition.worker_stream.is_null());
        assert!(partition.codec_sm_count >= 8);
        assert!(partition.compute_sm_count >= 16);
        assert!(partition.compute_coscheduled_alignment >= 8);
        assert!(partition.codec_sm_count + partition.compute_sm_count <= total_sms as u32);
        assert_eq!(owner.offload_context(), partition.codec_context);
        assert_eq!(owner.execution_context(), partition.compute_context);
        assert_ne!(owner.offload_context(), owner.execution_context());
        assert_ne!(owner.offload_context(), owner.context);
        // Bounded serving + codec cubins automatically lower CU_LIMIT_STACK_SIZE uniformly.
        let applied = owner
            .applied_stack_limit
            .as_ref()
            .expect("2-way partition with bounded compute/codec cubins must lower stack");
        assert_eq!(applied.recorded, 4096);
        assert_eq!(applied.target, 32);
        assert_eq!(
            unsafe { query_context_limit(&driver, partition.compute_context, 0) },
            32
        );
        assert_eq!(
            unsafe { query_context_limit(&driver, partition.codec_context, 0) },
            32
        );

        let row_bytes = 16 * 65_536 + 65_536;
        let page_bytes = 32_768;
        let page_plan = GpuPlan::from_plan(
            &Plan::new(
                page_bytes,
                &[Field {
                    offset: 0,
                    length: page_bytes,
                    encoding: Encoding::Fp8Page512,
                }],
            )
            .unwrap(),
        )
        .unwrap();
        let row_plan = GpuPlan::from_plan(
            &Plan::new(
                row_bytes,
                &[
                    Field {
                        offset: 0,
                        length: 16 * 65_536,
                        encoding: Encoding::Float32Matrix128,
                    },
                    Field {
                        offset: 16 * 65_536,
                        length: 65_536,
                        encoding: Encoding::Bfloat16,
                    },
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let codec_ctx = owner.offload_context() as usize;
        let compute_ctx = owner.execution_context() as usize;
        let codec_stream = crate::cuda::Stream::open_lowest_priority(codec_ctx, 0).unwrap();
        let codec_event = codec_stream.blocking_event().unwrap();
        let mut gpu_codec =
            GpuRankCodec::new(&page_plan, &row_plan, 4, &codec_cubin, &codec_stream, &codec_event)
                .unwrap();

        let mut raw_row = vec![0u8; row_bytes];
        for (i, chunk) in raw_row[..16 * 65_536].chunks_exact_mut(4).enumerate() {
            let v = ((i % 128) as f32 * 0.001 + (i / 128) as f32 * 0.0001).to_bits();
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (i, chunk) in raw_row[16 * 65_536..].chunks_exact_mut(2).enumerate() {
            let v = 0x3c00u16.wrapping_add((i % 32) as u16);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let d_src = codec_stream.alloc_device(row_bytes).unwrap();
        let d_dst = codec_stream.alloc_device(row_bytes).unwrap();
        let mut h_io = codec_stream.host_buffer(row_bytes).unwrap();
        h_io.bytes_mut().copy_from_slice(&raw_row);
        unsafe {
            codec_stream
                .copy_htod_async(d_src.ptr(), h_io.address() as _, row_bytes)
                .unwrap();
        }
        codec_stream.synchronize().unwrap();

        let coop_idx = owner
            .names
            .iter()
            .position(|name| name == "coop_step")
            .unwrap();
        let coop_graph = owner.executables[coop_idx] as usize;
        let compute_sms = partition.compute_sm_count;
        let compute_addr = owner.allocation("compute_state").unwrap().address;
        let compute_stream = crate::cuda::Stream::open(compute_ctx, 0).unwrap();
        let compute_host = compute_stream.host_buffer(4096).unwrap();

        let stop_flag = AtomicBool::new(false);
        let coop_steps = AtomicU64::new(0);
        let codec_rounds = AtomicU64::new(0);
        std::thread::scope(|s| {
            let stop_ref = &stop_flag;
            let coop_ref = &coop_steps;
            let compute_handle = s.spawn(move || {
                while !stop_ref.load(Ordering::Relaxed) {
                    compute_stream.launch(coop_graph).unwrap();
                    compute_stream.synchronize().unwrap();
                    coop_ref.fetch_add(1, Ordering::Relaxed);
                }
                unsafe {
                    compute_stream
                        .download(&compute_host, compute_addr, 4096)
                        .unwrap();
                }
                compute_stream.synchronize().unwrap();
                let words: Vec<i32> = compute_host
                    .bytes()
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(words[2] as u32, compute_sms);
                assert_eq!(words[256], step_val * 1000 + (compute_sms as i32 - 1) + 7);
                (compute_stream, compute_host)
            });

            let stop_ref = &stop_flag;
            let codec_ref = &codec_rounds;
            let row_plan_ref = &row_plan;
            let raw_row_ref = &raw_row;
            let src_ptr = d_src.ptr();
            let dst_ptr = d_dst.ptr();
            let profile = [0x42u8; 32];
            let codec_handle = s.spawn(move || {
                while !stop_ref.load(Ordering::Relaxed) {
                    let src_spans = [DeviceSpan {
                        device: src_ptr,
                        offset: 0,
                        length: row_bytes,
                    }];
                    let (unit, pkt) = gpu_codec
                        .encode_from_device_with(
                            row_plan_ref,
                            PackedUnit {
                                kind: 1,
                                logical_index: 0,
                                original_length: row_bytes as u64,
                                ..Default::default()
                            },
                            &profile,
                            &src_spans,
                            &codec_stream,
                            &codec_event,
                            |u, data| (u, data.to_vec()),
                        )
                        .unwrap();
                    assert_eq!(unit.representation, Representation::Packet as i32);
                    assert!(unit.stored_length < row_bytes as u64);
                    let dst_spans = [DeviceSpan {
                        device: dst_ptr,
                        offset: 0,
                        length: row_bytes,
                    }];
                    gpu_codec
                        .decode_to_device(
                            row_plan_ref,
                            &[pkt.as_slice()],
                            &dst_spans,
                            unit.stored_crc,
                            unit.original_crc,
                            &codec_stream,
                            &codec_event,
                        )
                        .unwrap();
                    codec_ref.fetch_add(1, Ordering::Relaxed);
                }
                h_io.bytes_mut().fill(0);
                unsafe {
                    codec_stream
                        .download(&h_io, dst_ptr as usize, row_bytes)
                        .unwrap();
                }
                codec_stream.synchronize().unwrap();
                assert_eq!(h_io.bytes(), raw_row_ref.as_slice());
                (gpu_codec, codec_stream, codec_event, h_io)
            });

            std::thread::sleep(Duration::from_millis(500));
            stop_flag.store(true, Ordering::Relaxed);

            let (compute_stream, compute_host) = compute_handle.join().unwrap();
            let (gpu_codec, codec_stream, codec_event, h_io) = codec_handle.join().unwrap();
            let steps = coop_steps.load(Ordering::Relaxed);
            let rounds = codec_rounds.load(Ordering::Relaxed);
            eprintln!(
                "2-way Green Context SM120 check: codec={} SMs, compute={} SMs (cosched={}) | \
                 concurrent_coop={steps} | gpu_codec_rounds={rounds}",
                partition.codec_sm_count,
                partition.compute_sm_count,
                partition.compute_coscheduled_alignment,
            );
            assert!(steps >= 200, "cooperative compute stalled: only {steps} steps");
            assert!(rounds >= 20, "GPU codec stalled: only {rounds} rounds");
            drop((gpu_codec, d_src, d_dst, h_io, codec_event, codec_stream));
            drop((compute_host, compute_stream));
        });
        drop(owner);
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU with CUDA Green Context driver APIs"]
    fn cuda_split_by_count_fallback_partitions_two_way_and_three_way() {
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            // Exercise 2-way preflight on a fresh scoped thread with no current CUDA context
            // (matching production `load_agreeing` scoped-thread preflight).
            std::thread::scope(|s| {
                s.spawn(|| {
                    GreenContextPartition::preflight_with_strategy(
                        &driver,
                        device,
                        PartitionRequest::Codec,
                        16,
                        8,
                        false,
                    )
                    .unwrap();
                })
                .join()
                .unwrap();
            });

            let mut primary = null_mut();
            driver
                .check("cuDevicePrimaryCtxRetain", (driver.primary_ctx_retain)(&mut primary, device))
                .unwrap();
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(primary))
                .unwrap();

            // 2-way (codec, compute) creation through cuDevSmResourceSplitByCount.
            let mut two_way = GreenContextPartition::create_with_strategy(
                &driver,
                device,
                PartitionRequest::Codec,
                16,
                8,
                false,
            )
            .unwrap();
            assert!(!two_way.structured_split);
            assert!(two_way.worker_green_ctx.is_null());
            assert!(!two_way.codec_green_ctx.is_null());
            assert!(!two_way.compute_green_ctx.is_null());
            assert!(two_way.codec_sm_count >= 8);
            assert!(two_way.compute_sm_count >= 16);
            // A smaller reported alignment is not proof of the requested width.
            assert!(two_way.compute_coscheduled_alignment >= 1);
            if two_way.compute_coscheduled_alignment < 8 {
                super::super::cluster_probe_tests::check_partition_occupancy(
                    &driver, primary, &two_way, 8,
                );
            }
            // Also verify Stream::open_lowest_priority detects green context (while primary
            // context reports false) and copy_batch succeeds from registered host memory into a
            // cuMemMap VMM allocation on the green-context stream.
            let primary_stream = crate::cuda::Stream::open(primary as usize, 0).unwrap();
            assert!(!primary_stream.is_green_ctx());
            drop(primary_stream);

            let codec_stream =
                crate::cuda::Stream::open_lowest_priority(two_way.codec_context as usize, 0)
                    .unwrap();
            assert!(codec_stream.is_green_ctx());
            let mut props = crate::runtime_core::driver::AllocationProperties {
                kind: 1,
                handles: 0,
                location: crate::runtime_core::driver::Location { kind: 1, device },
                windows: null_mut(),
                flags: [0; 8],
            };
            let mut granularity = 0usize;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut granularity, &props, 0),
                )
                .unwrap();
            let vmm_size = granularity.max(2 << 20);
            let mut vmm_va = 0u64;
            let mut vmm_handle = 0u64;
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut vmm_va, vmm_size, granularity, 0, 0),
                )
                .unwrap();
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut vmm_handle, vmm_size, &mut props, 0),
                )
                .unwrap();
            driver
                .check("cuMemMap", (driver.map)(vmm_va, vmm_size, 0, vmm_handle, 0))
                .unwrap();
            let access = crate::runtime_core::driver::Access {
                location: crate::runtime_core::driver::Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check(
                    "cuMemSetAccess",
                    (driver.access)(vmm_va, vmm_size, &access, 1),
                )
                .unwrap();
            let host_ptr = crate::os::map_host(4096).unwrap();
            std::slice::from_raw_parts_mut(host_ptr as *mut u8, 4096).fill(0x5a);
            let reg = crate::cuda::register_host(primary as usize, host_ptr, 4096).unwrap();
            codec_stream
                .copy_batch(&[vmm_va], &[reg.device_address()], &[4096])
                .unwrap();
            codec_stream.synchronize().unwrap();
            let verify = codec_stream.host_buffer(4096).unwrap();
            codec_stream
                .download(&verify, vmm_va as usize, 4096)
                .unwrap();
            codec_stream.synchronize().unwrap();
            assert_eq!(verify.bytes(), &[0x5au8; 4096]);
            drop((verify, reg, codec_stream));
            crate::os::unmap_host(host_ptr, 4096);
            let _ = (driver.unmap)(vmm_va, vmm_size);
            let _ = (driver.physical_release)(vmm_handle);
            let _ = (driver.release_address)(vmm_va, vmm_size);
            two_way.destroy_streams(&driver);
            two_way.destroy_green_contexts(&driver);

            // 3-way (worker, codec, compute) preflight + creation through cuDevSmResourceSplitByCount.
            GreenContextPartition::preflight_with_strategy(
                &driver,
                device,
                PartitionRequest::WorkerAndCodec(NonZeroU32::new(8).unwrap()),
                16,
                8,
                false,
            )
            .unwrap();
            let mut three_way = GreenContextPartition::create_with_strategy(
                &driver,
                device,
                PartitionRequest::WorkerAndCodec(NonZeroU32::new(8).unwrap()),
                16,
                8,
                false,
            )
            .unwrap();
            assert!(!three_way.structured_split);
            assert!(!three_way.worker_green_ctx.is_null());
            assert!(!three_way.codec_green_ctx.is_null());
            assert!(!three_way.compute_green_ctx.is_null());
            assert!(three_way.worker_sm_count >= 8);
            assert!(three_way.codec_sm_count >= 8);
            assert!(three_way.compute_sm_count >= 16);
            assert!(three_way.compute_coscheduled_alignment >= 1);
            if three_way.compute_coscheduled_alignment < 8 {
                super::super::cluster_probe_tests::check_partition_occupancy(
                    &driver, primary, &three_way, 8,
                );
            }
            three_way.destroy_streams(&driver);
            three_way.destroy_green_contexts(&driver);

            let _ = (driver.primary_ctx_release)(device);
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU with Green Context support and nvcc"]
    fn cuda_unpartitioned_sm_bounds_and_fixed_cooperative_policy_fail_closed() {
        use super::super::{
            NativeResources,
            format::{Allocation, Context, Core, Function, Graph, Memory, Module},
            protobuf::wire,
        };
        use prost::Message;
        use std::collections::HashMap;

        let driver = Driver::load().unwrap();
        let (major, minor, total_sms, max_smem_per_sm, max_smem_optin) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, device),
                    )
                    .unwrap();
                val
            };
            (attr(75), attr(76), attr(16), attr(81), attr(97))
        };
        assert!(driver.green_ctx.is_some());
        assert!(total_sms >= 16);
        let one_block_smem = ((max_smem_per_sm as u32) / 2 + 4096).min(max_smem_optin as u32);

        let nvcc = ["/usr/local/cuda-13.2/bin/nvcc", "/opt/cuda/bin/nvcc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-fixed-coop-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        let cu_source = r#"
extern "C" __global__ void record_coop_grid(int* out, int slot) {
    extern __shared__ unsigned int dyn_smem[];
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dyn_smem[0] = gridDim.x;
        out[slot] = static_cast<int>(dyn_smem[0]);
    }
}
"#;
        std::fs::write(&cu_path, cu_source).unwrap();
        let compiled = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc");
        assert!(
            compiled.status.success(),
            "nvcc failed: {}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let encode_record = |bytes: Vec<u8>, dst: &mut Vec<u8>| {
            dst.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            dst.extend_from_slice(&bytes);
        };
        let ptr_blob = |allocation: &str, offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: allocation.into(),
                    offset,
                }),
                kind: wire::RelocationKind::Pointer as i32,
            }],
        };
        let coop_attr = || wire::Attribute {
            id: 2,
            value: Some(wire::Blob {
                data: {
                    let mut bytes = vec![0u8; 64];
                    bytes[0] = 1;
                    bytes
                },
                relocations: vec![],
            }),
        };
        let make_kernel = |grid_x: u32, slot: i32, policy: i32| {
            wire::Node {
                operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                    function: 0,
                    grid: vec![grid_x, 1, 1],
                    block: vec![256, 1, 1],
                    shared: one_block_smem,
                    arguments: vec![
                        ptr_blob("out", 0),
                        wire::Blob {
                            data: slot.to_le_bytes().to_vec(),
                            relocations: vec![],
                        },
                    ],
                    attributes: vec![coop_attr()],
                    cooperative_grid_policy: policy,
                })),
            }
            .encode_to_vec()
        };

        let mut fixed_oversized_records = Vec::new();
        encode_record(
            make_kernel(
                total_sms as u32,
                0,
                wire::CooperativeGridPolicy::Fixed as i32,
            ),
            &mut fixed_oversized_records,
        );
        let mut mixed_records = Vec::new();
        encode_record(
            make_kernel(
                total_sms as u32,
                0,
                wire::CooperativeGridPolicy::ClampLargestAxis as i32,
            ),
            &mut mixed_records,
        );
        encode_record(
            make_kernel(16, 1, wire::CooperativeGridPolicy::Fixed as i32),
            &mut mixed_records,
        );
        encode_record(
            wire::Edge {
                source: 0,
                destination: 1,
                data: vec![0; 8],
            }
            .encode_to_vec(),
            &mut mixed_records,
        );

        let mut blobs = HashMap::new();
        blobs.insert("fixed_coop.cubin".to_string(), cubin_bytes);
        blobs.insert("g_fixed_oversized".to_string(), fixed_oversized_records);
        blobs.insert("g_mixed".to_string(), mixed_records);
        let files = TestFiles(blobs);

        let make_core =
            |resource: &str, node_count: usize, edge_count: usize, min_sms: u32, max_cluster: u32| {
                Core {
                    resources: HashMap::new(),
                    architecture: [major, minor],
                    strided_initializers: vec![],
                    allocations: vec![Allocation {
                        name: "out".into(),
                        nbytes: 2 << 20,
                        alignment: 2 << 20,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: Memory::Device,
                        sizing: None,
                    }],
                    modules: vec![Module {
                        name: "m".into(),
                        file: "fixed_coop.cubin".into(),
                        globals: vec![],
                    }],
                    functions: vec![Function {
                        id: 0,
                        module: "m".into(),
                        symbol: "record_coop_grid".into(),
                        parameter_sizes: vec![8, 4],
                        attributes: vec![],
                    }],
                    events: vec![],
                    graphs: vec![Graph {
                        name: "step".into(),
                        flags: 0,
                        resource: resource.into(),
                        node_count,
                        edge_count,
                        functions: vec![0],
                        min_compute_sms: min_sms,
                        max_cluster_size: max_cluster,
                    }],
                    context: Context {
                        flags: 0x08,
                        cache: 0,
                        limits: vec![],
                    },
                    reservations: vec![],
                    execution: None,
                    external_extents: vec![],
                }
            };

        // 1. min_compute_sms > device_sms fails unconditionally even without Green Contexts.
        let too_many_sms = make_core("g_fixed_oversized", 1, 0, total_sms as u32 + 1, 0);
        let err_min = match unsafe { NativeResources::initialize_with_options(&too_many_sms, 0, false) } {
            Ok(_) => panic!("min_compute_sms > device_sms must fail without Green Context"),
            Err(err) => err.to_string(),
        };
        assert!(
            err_min.contains("requires at least") && err_min.contains("but device has"),
            "unexpected unpartitioned min_compute_sms error: {err_min}"
        );

        // 2. max_cluster_size > device_sms fails unconditionally even without Green Contexts.
        let too_large_cluster = make_core("g_fixed_oversized", 1, 0, 0, total_sms as u32 + 1);
        let err_cluster = match unsafe {
            NativeResources::initialize_with_options(&too_large_cluster, 0, false)
        } {
            Ok(_) => panic!("max_cluster_size > device_sms must fail without Green Context"),
            Err(err) => err.to_string(),
        };
        assert!(
            err_cluster.contains("declares cluster size") && err_cluster.contains("exceeding device SM count"),
            "unexpected unpartitioned max_cluster_size error: {err_cluster}"
        );

        // 3. FIXED cooperative kernel exceeding a 2-way Green Context partition fails closed
        //    instead of silently clamping grid.x, even when graph.min_compute_sms is 0.
        let fixed_core = make_core("g_fixed_oversized", 1, 0, 0, 0);
        let phase = crate::startup::StartupProgress::silent().phase("Fixed reject", None);
        let mut owner =
            unsafe { NativeResources::initialize_with_options(&fixed_core, 0, true).unwrap() };
        unsafe {
            owner.reserve(&fixed_core).unwrap();
            owner.allocate(&fixed_core, &phase).unwrap();
            owner.load_payload(&files, &fixed_core, &phase, 1).unwrap();
            owner
                .prepare_kernels(&files, &fixed_core, &phase, None, true)
                .unwrap();
        }
        let err_fixed = unsafe {
            owner
                .prepare_graphs(&files, &fixed_core, &phase)
                .expect_err("fixed cooperative kernel exceeding Green Context partition must fail")
        }
        .to_string();
        assert!(
            err_fixed.contains("fixed-grid cooperative kernel record_coop_grid")
                && err_fixed.contains("--lossless-kv-compression cpu"),
            "unexpected fixed cooperative rejection: {err_fixed}"
        );
        drop(owner);

        // 4. Mixed graph: ClampLargestAxis clamps to compute_sm_count while Fixed(16) keeps 16.
        let mixed_core = make_core("g_mixed", 2, 1, 16, 0);
        let phase_mixed = crate::startup::StartupProgress::silent().phase("Mixed coop", None);
        let mut mixed_owner =
            unsafe { NativeResources::initialize_with_options(&mixed_core, 0, true).unwrap() };
        unsafe {
            mixed_owner.reserve(&mixed_core).unwrap();
            mixed_owner.allocate(&mixed_core, &phase_mixed).unwrap();
            mixed_owner
                .load_payload(&files, &mixed_core, &phase_mixed, 1)
                .unwrap();
            mixed_owner
                .prepare_kernels(&files, &mixed_core, &phase_mixed, None, true)
                .unwrap();
            mixed_owner
                .prepare_graphs(&files, &mixed_core, &phase_mixed)
                .unwrap();
        }
        let compute_sms = mixed_owner.green_partition.as_ref().unwrap().compute_sm_count;
        assert!(compute_sms < total_sms as u32 && compute_sms >= 16);
        let worker = unsafe { crate::ReplayWorker::new(mixed_owner.graph_bundle(), 1).unwrap() };
        worker.submit(0, 1).unwrap();
        let result = worker
            .poll(std::time::Duration::from_secs(10))
            .unwrap()
            .unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        let out_bytes = mixed_owner.download("out").unwrap();
        let slot0 = i32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
        let slot1 = i32::from_le_bytes(out_bytes[4..8].try_into().unwrap());
        assert_eq!(slot0, compute_sms as i32, "clampable kernel should clamp to partition SMs");
        assert_eq!(slot1, 16, "fixed cooperative kernel must retain exact captured grid");
        assert!(worker.close().drained);
        drop(mixed_owner);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU and nvcc"]
    fn cuda_automatic_stack_limit_raises_above_recorded_within_vram_budget() {
        use super::super::{
            NativeResources,
            format::{Context, Core, Function, Module},
        };
        use std::collections::HashMap;

        let driver = Driver::load().unwrap();
        let (major, minor) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, device),
                    )
                    .unwrap();
                val
            };
            (attr(75), attr(76))
        };
        let nvcc = [
            "/usr/local/cuda-13.2/bin/nvcc",
            "/usr/local/cuda/bin/nvcc",
            "/opt/cuda/bin/nvcc",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
        .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-stack-raise-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        );
        let cu_path = std::env::temp_dir().join(format!("{unique}.cu"));
        let cubin_path = std::env::temp_dir().join(format!("{unique}.cubin"));
        std::fs::write(
            &cu_path,
            r#"
extern "C" __global__ void stack_256(int* out, int i) {
    volatile int buf[64];
    buf[i & 63] = i;
    *out = buf[(i + 1) & 63];
}
"#,
        )
        .unwrap();
        let compiled = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute nvcc");
        assert!(
            compiled.status.success(),
            "nvcc failed ({}): {}",
            compiled.status,
            String::from_utf8_lossy(&compiled.stderr)
        );
        let cubin_bytes = std::fs::read(&cubin_path).unwrap();
        let _ = std::fs::remove_file(&cu_path);
        let _ = std::fs::remove_file(&cubin_path);

        let mut blobs = HashMap::new();
        blobs.insert("raise.cubin".to_string(), cubin_bytes);
        let files = TestFiles(blobs);
        let core = Core {
            resources: HashMap::new(),
            architecture: [major, minor],
            strided_initializers: vec![],
            allocations: vec![],
            modules: vec![Module {
                name: "raise_mod".into(),
                file: "raise.cubin".into(),
                globals: vec![],
            }],
            functions: vec![Function {
                id: 0,
                module: "raise_mod".into(),
                symbol: "stack_256".into(),
                parameter_sizes: vec![8, 4],
                attributes: vec![],
            }],
            events: vec![],
            graphs: vec![],
            context: Context {
                flags: 0x08,
                cache: 0,
                limits: vec![[0, 64]],
            },
            reservations: vec![],
            execution: None,
            external_extents: vec![],
        };

        let phase = crate::startup::StartupProgress::silent().phase("Raise stack test", None);
        let mut owner =
            unsafe { NativeResources::initialize_with_options(&core, 0, false).unwrap() };
        unsafe {
            owner.reserve(&core).unwrap();
            owner.allocate(&core, &phase).unwrap();
            owner.load_payload(&files, &core, &phase, 1).unwrap();
            owner
                .prepare_kernels_with_codec(&files, &core, &phase, None, false, None, None)
                .unwrap();
        }
        let applied = owner
            .applied_stack_limit
            .as_ref()
            .expect("verified stack >= 256 B should automatically raise recorded 64 B limit");
        assert_eq!(applied.recorded, 64);
        assert!(
            applied.target >= 256 && applied.target % 32 == 0,
            "unexpected raised target: {applied:?}"
        );
        assert_eq!(
            unsafe { query_context_limit(&driver, owner.context, 0) },
            applied.target
        );
        drop(owner);
    }
}
