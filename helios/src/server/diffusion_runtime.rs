/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native diffusion input packing and single-worker graph runtime.

use std::{
    collections::VecDeque,
    ops::ControlFlow,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc as async_mpsc};

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::Fence,
    execution::{
        Dtype, ExecutionManifest, FrameCompletion, GraphKind, PersistentWorkerDescriptor,
        PersistentWorkerSnapshot, RankExecutor, RankPeers, SleepController, SleepLevel,
        SleepOutcome, SleepStatus, Upload, WakeOutcome,
    },
    frontend::images::{PreparedImageInput, ProcessedImages},
    model::{
        CoreCapabilities, CoreParameters, ModelConfig,
        contract::{GraphContract, InputIndexing, ValueBinding, ValueSource},
        inputs::UploadBatch,
    },
    scheduler::{
        DiffusionCatalog, DiffusionPolicyConfig, DiffusionRequestSpec, DiffusionScheduler,
        DiffusionStep, RequestHandle, RequestScheduler,
    },
};

/// Resolved host input binding for one prepared diffusion graph.
struct BoundDiffusionInput {
    binding: ValueBinding,
    dtype: Dtype,
    width: usize,
    elements: usize,
}

/// Resolved host upload plan for one prepared diffusion graph.
struct BoundDiffusionGraph {
    semantics: GraphContract,
    inputs: Vec<BoundDiffusionInput>,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    packed_tokens: usize,
}

/// Validated, pre-allocated host input packer for diffusion graphs.
pub(crate) struct DiffusionInputs {
    graphs: Vec<Option<BoundDiffusionGraph>>,
    request_capacity: usize,
    features_per_request: usize,
    feature_slots: usize,
    staging: UploadBatch,
    integers: Vec<i64>,
    core_parameters: Vec<f32>,
    values: Vec<i64>,
}

impl DiffusionInputs {
    pub(crate) fn new(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        config.contract.validate(manifest)?;
        let request_capacity = manifest.request_capacity();
        let graphs = manifest
            .graphs
            .iter()
            .map(|graph| {
                if !graph.kind.is_diffusion() {
                    return Ok(None);
                }
                let semantics = config.contract.graph(&graph.name)?;
                let inputs = semantics
                    .inputs
                    .iter()
                    .map(|binding| {
                        let buffer = manifest.buffer(&binding.buffer)?;
                        let elements = buffer.nbytes / buffer.dtype.size();
                        let width = match binding.indexing {
                            InputIndexing::Scalar => elements,
                            _ => buffer.shape.get(1..).unwrap_or(&[]).iter().product(),
                        };
                        use InputIndexing::*;
                        use ValueSource::*;
                        let row_or_single_scalar = matches!(
                            binding.indexing,
                            SubmissionRow | RequestRow | ActiveRow
                        ) || (binding.indexing == Scalar && graph.batch_capacity == 1);
                        let valid_indexing = match binding.source {
                            LiveRows => binding.indexing == Scalar,
                            Constant => binding.indexing != PackedToken,
                            PromptToken => binding.indexing == PackedToken,
                            PromptPosition | ImageFeatureIndex => {
                                graph.kind == GraphKind::DiffusionEncode
                                    && binding.indexing == PackedToken
                            }
                            ImageFeatureSlot => {
                                graph.kind == GraphKind::DiffusionEncode && row_or_single_scalar
                            }
                            LiveStateRows => matches!(
                                binding.indexing,
                                RequestRow | SubmissionRow | ActiveRow
                            ),
                            RequestSlot
                            | RequestGeneration
                            | QueryLength
                            | LiveStateRow
                            | SamplingSeed
                            | DiffusionStepIndex
                            | DiffusionStepCount
                            | ImageWidth
                            | ImageHeight
                            | VideoFrames => row_or_single_scalar,
                            CoreParameter => matches!(
                                binding.indexing,
                                SubmissionRow | RequestRow | ActiveRow
                            ),
                            _ => return Err(format!(
                                "unsupported diffusion value source {:?} on buffer {}",
                                binding.source, binding.buffer
                            )
                            .into()),
                        };
                        if !valid_indexing {
                            return Err(format!(
                                "diffusion input {} has incompatible indexing {:?}",
                                binding.buffer, binding.indexing
                            )
                            .into());
                        }
                        if matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow)
                            && request_capacity
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                        {
                            return Err(
                                "diffusion row input cannot cover prepared request slots".into(),
                            );
                        }
                        if binding.source == CoreParameter && binding.value_offset != 0 {
                            return Err(
                                "core-parameter value_offset must be zero".into(),
                            );
                        }
                        if binding.indexing == PackedToken {
                            let required_tokens = graph.packed_tokens();
                            if required_tokens
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                            {
                                return Err(
                                    "packed diffusion input cannot cover graph token capacity"
                                        .into(),
                                );
                            }
                        }
                        let expected_width = match binding.source {
                            LiveStateRows => {
                                if width < semantics.state_rows_per_request {
                                    return Err(
                                        "state-row input does not cover graph storage extent"
                                            .into(),
                                    );
                                }
                                width
                            }
                            PromptPosition => {
                                if width != 1 && width != 3 {
                                    return Err(
                                        "diffusion prompt position input requires width 1 or 3"
                                            .into(),
                                    );
                                }
                                width
                            }
                            Constant if binding.indexing == Scalar => width,
                            _ => 1,
                        };
                        let dtype_ok = match binding.source {
                            RequestGeneration | SamplingSeed => buffer.dtype == Dtype::Int64,
                            CoreParameter => buffer.dtype == Dtype::Float32,
                            _ => matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64),
                        };
                        if width == 0
                            || width != expected_width
                            || !dtype_ok
                            || (binding.indexing != Scalar
                                && graph
                                    .batch_capacity
                                    .checked_mul(width)
                                    .is_none_or(|required| elements < required))
                        {
                            return Err(format!(
                                "invalid shape or dtype for diffusion input {}",
                                binding.buffer
                            )
                            .into());
                        }
                        Ok(BoundDiffusionInput {
                            binding: binding.clone(),
                            dtype: buffer.dtype,
                            width,
                            elements,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Some(BoundDiffusionGraph {
                    semantics: semantics.clone(),
                    inputs,
                    kind: graph.kind,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_tokens(),
                }))
            })
            .collect::<Result<Vec<_>>>()?;

        let max_elements = graphs
            .iter()
            .flatten()
            .flat_map(|g| &g.inputs)
            .map(|b| b.elements)
            .max()
            .unwrap_or(0);
        let core_param_cap = if graphs.iter().flatten().flat_map(|g| &g.inputs).any(|b| {
            b.binding.source == ValueSource::CoreParameter
                && b.binding.indexing == InputIndexing::SubmissionRow
        }) {
            request_capacity
        } else {
            0
        };
        Ok(Self {
            graphs,
            request_capacity,
            features_per_request: config.contract.vision.features_per_request,
            feature_slots: config.contract.vision.feature_slots,
            staging: UploadBatch::default(),
            integers: Vec::with_capacity(max_elements),
            core_parameters: Vec::with_capacity(core_param_cap),
            values: Vec::with_capacity(max_elements),
        })
    }

    fn resolve_image_slot(feature_slots: usize, slot: Option<usize>) -> Result<i64> {
        match slot {
            Some(s) => {
                if feature_slots == 0 || s >= feature_slots {
                    return Err("diffusion image feature slot exceeds prepared arena".into());
                }
                Ok(s as i64)
            }
            None => Ok(-1),
        }
    }

    #[cfg(test)]
    pub(crate) fn pack(
        &mut self,
        step: &DiffusionStep,
        requests: &[Option<&DiffusionRequest>],
        image_slots: &[Option<usize>],
        catalog: &DiffusionCatalog,
    ) -> Result<()> {
        self.pack_inner(step, catalog, |slot| {
            let req = requests.get(slot).and_then(|entry| *entry)?;
            let image_slot = image_slots.get(slot).copied().flatten();
            Some((req, image_slot))
        })
    }

    pub(super) fn pack_active(
        &mut self,
        step: &DiffusionStep,
        active: &[Option<ActiveDiffusion>],
        catalog: &DiffusionCatalog,
    ) -> Result<()> {
        self.pack_inner(step, catalog, |slot| {
            let entry = active.get(slot).and_then(Option::as_ref)?;
            Some((&entry.incoming.request, entry.image_slot))
        })
    }

    fn pack_inner<'a>(
        &mut self,
        step: &DiffusionStep,
        catalog: &DiffusionCatalog,
        lookup: impl Fn(usize) -> Option<(&'a DiffusionRequest, Option<usize>)>,
    ) -> Result<()> {
        let graph = self
            .graphs
            .get(step.graph_index)
            .and_then(Option::as_ref)
            .filter(|g| g.kind == step.kind)
            .ok_or("diffusion step references an unknown or non-diffusion graph index")?;
        if step.lanes.is_empty() || step.lanes.len() > graph.batch {
            return Err("diffusion step lane count exceeds graph batch capacity".into());
        }
        let mut seen = 0u64;
        for lane in &step.lanes {
            if lane.slot >= self.request_capacity || lookup(lane.slot).is_none() {
                return Err("diffusion lane references a missing active request".into());
            }
            if lane.state_row == 0 {
                return Err("diffusion lane cannot target reserved null state row 0".into());
            }
            let bit = 1u64 << lane.slot;
            if seen & bit != 0 {
                return Err("diffusion step contains duplicate physical slots".into());
            }
            seen |= bit;
        }

        self.staging.clear();
        let state_rows_per_request = graph.semantics.state_rows_per_request;

        for input in &graph.inputs {
            let binding = &input.binding;
            if binding.indexing == InputIndexing::Scalar {
                self.integers.clear();
                let scalar = match binding.source {
                    ValueSource::Constant => 0i64,
                    ValueSource::LiveRows => step.lanes.len() as i64,
                    _ => {
                        let lane = step.lanes[0];
                        let (req, image_slot) = lookup(lane.slot).unwrap();
                        let res = catalog
                            .resolution(lane.resolution_index)
                            .ok_or("diffusion lane references unknown resolution")?;
                        match binding.source {
                            ValueSource::RequestSlot => lane.slot as i64,
                            ValueSource::RequestGeneration => lane.generation as i64,
                            ValueSource::QueryLength => req.prompt_tokens.len() as i64,
                            ValueSource::LiveStateRow => lane.state_row as i64,
                            ValueSource::SamplingSeed => req.seed as i64,
                            ValueSource::DiffusionStepIndex => lane.step_index as i64,
                            ValueSource::DiffusionStepCount => lane.total_steps as i64,
                            ValueSource::ImageWidth => res.width as i64,
                            ValueSource::ImageHeight => res.height as i64,
                            ValueSource::VideoFrames => res.frames() as i64,
                            ValueSource::ImageFeatureSlot => {
                                Self::resolve_image_slot(self.feature_slots, image_slot)?
                            }
                            _ => return Err("unsupported scalar diffusion value source".into()),
                        }
                    }
                };
                self.integers.resize(input.width, scalar);
                write_integers(&mut self.staging, input, 0, &self.integers)?;
                continue;
            }

            if binding.indexing == InputIndexing::SubmissionRow {
                let elements = self
                    .request_capacity
                    .checked_mul(input.width)
                    .ok_or("submission-row input extent overflow")?;
                if elements > input.elements {
                    return Err("packed diffusion values exceed prepared input storage".into());
                }
                if binding.source == ValueSource::CoreParameter {
                    self.core_parameters.clear();
                    self.core_parameters.resize(elements, 0.0);
                } else {
                    self.integers.clear();
                    self.integers.resize(elements, binding.padding);
                }
            }

            let mut packed_offset: usize = 0;
            for (row, lane) in step.lanes.iter().enumerate() {
                let (req, image_slot) = lookup(lane.slot).unwrap();
                let res = catalog
                    .resolution(lane.resolution_index)
                    .ok_or("diffusion lane references unknown resolution")?;
                let destination = match binding.indexing {
                    InputIndexing::SubmissionRow | InputIndexing::ActiveRow => {
                        row.checked_mul(input.width)
                    }
                    InputIndexing::RequestRow => lane.slot.checked_mul(input.width),
                    InputIndexing::PackedToken => packed_offset.checked_mul(input.width),
                    InputIndexing::Scalar => unreachable!(),
                }
                .ok_or("packed diffusion input offset overflow")?;

                if binding.source == ValueSource::CoreParameter {
                    let value = req
                        .core_parameters
                        .get(&binding.parameter)
                        .copied()
                        .ok_or("diffusion request is missing a declared core parameter")?;
                    if destination
                        .checked_add(1)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed diffusion core parameter exceeds storage".into());
                    }
                    if binding.indexing == InputIndexing::SubmissionRow {
                        *self
                            .core_parameters
                            .get_mut(destination)
                            .ok_or("core-parameter staging overflow")? = value;
                    } else {
                        write_floats(
                            &mut self.staging,
                            input,
                            destination,
                            std::slice::from_ref(&value),
                        )?;
                    }
                    continue;
                }

                self.values.clear();
                let values = &mut self.values;
                match binding.source {
                    ValueSource::Constant => values.resize(input.width, 0),
                    ValueSource::RequestSlot => values.push(lane.slot as i64),
                    ValueSource::RequestGeneration => values.push(lane.generation as i64),
                    ValueSource::QueryLength => values.push(req.prompt_tokens.len() as i64),
                    ValueSource::PromptToken => {
                        if req.prompt_tokens.len() > graph.tokens
                            || packed_offset
                                .checked_add(req.prompt_tokens.len())
                                .is_none_or(|end| end > graph.packed_tokens)
                        {
                            return Err(
                                "diffusion prompt tokens exceed encode graph token capacity".into(),
                            );
                        }
                        values.extend(req.prompt_tokens.iter().map(|&t| t as i64));
                        packed_offset += req.prompt_tokens.len();
                    }
                    ValueSource::PromptPosition => {
                        let tokens_len = req.prompt_tokens.len();
                        let positions = &req.prompt_positions;
                        if tokens_len > graph.tokens
                            || packed_offset
                                .checked_add(graph.tokens)
                                .is_none_or(|end| end > graph.packed_tokens)
                        {
                            return Err(
                                "diffusion prompt positions exceed encode graph token capacity"
                                    .into(),
                            );
                        }
                        if positions.is_empty() {
                            for pos in 0..tokens_len {
                                let p = pos as i64;
                                if input.width == 1 {
                                    values.push(p);
                                } else {
                                    values.extend_from_slice(&[p, p, p]);
                                }
                            }
                        } else {
                            if positions.len() != tokens_len {
                                return Err(
                                    "diffusion prompt positions length does not match tokens"
                                        .into(),
                                );
                            }
                            for pos in positions {
                                if input.width == 1 {
                                    values.push(pos[0]);
                                } else {
                                    values.extend_from_slice(pos);
                                }
                            }
                        }
                        // Pad unused trailing bucket positions so stale values from prior
                        // longer requests never persist in device buffers.
                        values.resize(graph.tokens * input.width, binding.padding);
                        packed_offset += graph.tokens;
                    }
                    ValueSource::ImageFeatureIndex => {
                        let tokens_len = req.prompt_tokens.len();
                        let indices = &req.vision_token_indices;
                        if tokens_len > graph.tokens
                            || packed_offset
                                .checked_add(graph.tokens)
                                .is_none_or(|end| end > graph.packed_tokens)
                        {
                            return Err(
                                "diffusion vision token indices exceed encode graph token capacity"
                                    .into(),
                            );
                        }
                        if indices.is_empty() {
                            values.resize(graph.tokens, -1);
                        } else {
                            if indices.len() != tokens_len {
                                return Err(
                                    "diffusion vision token indices length does not match tokens"
                                        .into(),
                                );
                            }
                            let has_image_slot = image_slot.is_some();
                            for &idx in indices {
                                if idx < -1 {
                                    return Err(
                                        "diffusion image feature index cannot be below -1".into(),
                                    );
                                }
                                if idx >= 0 {
                                    if !has_image_slot {
                                        return Err(
                                            "diffusion vision token index requires an image feature slot"
                                                .into(),
                                        );
                                    }
                                    if (idx as usize) >= self.features_per_request {
                                        return Err(
                                            "diffusion image feature index exceeds prepared arena"
                                                .into(),
                                        );
                                    }
                                }
                                values.push(idx as i64);
                            }
                            // Pad unused trailing bucket positions with -1 so stale visual
                            // indices from prior longer requests never leak.
                            values.resize(graph.tokens, -1);
                        }
                        packed_offset += graph.tokens;
                    }
                    ValueSource::ImageFeatureSlot => {
                        values.push(Self::resolve_image_slot(self.feature_slots, image_slot)?);
                    }
                    ValueSource::LiveStateRows => {
                        let base = lane.state_row;
                        values.extend((0..input.width).map(|column| {
                            if column < state_rows_per_request {
                                (base + column) as i64
                            } else {
                                0
                            }
                        }));
                    }
                    ValueSource::LiveStateRow => values.push(lane.state_row as i64),
                    ValueSource::SamplingSeed => values.push(req.seed as i64),
                    ValueSource::DiffusionStepIndex => values.push(lane.step_index as i64),
                    ValueSource::DiffusionStepCount => values.push(lane.total_steps as i64),
                    ValueSource::ImageWidth => values.push(res.width as i64),
                    ValueSource::ImageHeight => values.push(res.height as i64),
                    ValueSource::VideoFrames => values.push(res.frames() as i64),
                    _ => return Err("unsupported diffusion value source".into()),
                }

                if values.is_empty() {
                    continue;
                }
                if destination
                    .checked_add(values.len())
                    .is_none_or(|end| end > input.elements)
                {
                    return Err("packed diffusion values exceed prepared input storage".into());
                }
                if binding.indexing == InputIndexing::SubmissionRow {
                    if values.len() != input.width {
                        return Err("diffusion submission row has invalid value count".into());
                    }
                    let end = destination
                        .checked_add(input.width)
                        .ok_or("submission-row input extent overflow")?;
                    let target = self
                        .integers
                        .get_mut(destination..end)
                        .ok_or("packed diffusion values exceed staging storage")?;
                    for (to, value) in target.iter_mut().zip(values.iter()) {
                        *to = value
                            .checked_add(binding.value_offset)
                            .ok_or("diffusion input value overflow")?;
                    }
                } else {
                    write_integers(&mut self.staging, input, destination, values)?;
                }
            }

            if binding.indexing == InputIndexing::SubmissionRow {
                if binding.source == ValueSource::CoreParameter {
                    write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                } else {
                    write_raw(
                        &mut self.staging,
                        input,
                        0,
                        self.integers.len(),
                        self.integers.iter().copied(),
                    )?;
                }
            }
        }

        Ok(())
    }

    pub(crate) fn uploads(&self) -> Vec<Upload<'_>> {
        self.staging.uploads()
    }
}

fn write_floats(
    staging: &mut UploadBatch,
    input: &BoundDiffusionInput,
    offset: usize,
    values: &[f32],
) -> Result<()> {
    if input.dtype != Dtype::Float32 {
        return Err("floating-point diffusion source requires a float32 buffer".into());
    }
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed diffusion values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed diffusion byte offset overflow")?;
    staging.put(
        &input.binding.buffer,
        byte_offset,
        values.iter().flat_map(|v| (*v).to_le_bytes()),
    );
    Ok(())
}

fn write_integers(
    staging: &mut UploadBatch,
    input: &BoundDiffusionInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed diffusion values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed diffusion byte offset overflow")?;
    let value_offset = input.binding.value_offset;
    match input.dtype {
        Dtype::Int64 => {
            for &value in values {
                if value.checked_add(value_offset).is_none() {
                    return Err("diffusion input value overflow".into());
                }
            }
            staging.i64(
                &input.binding.buffer,
                byte_offset,
                values.iter().map(|&v| v + value_offset),
            );
        }
        Dtype::Int32 => {
            for &value in values {
                let adjusted = value
                    .checked_add(value_offset)
                    .ok_or("diffusion input value overflow")?;
                if i32::try_from(adjusted).is_err() {
                    return Err("diffusion input value exceeds int32".into());
                }
            }
            staging.i32(
                &input.binding.buffer,
                byte_offset,
                values.iter().map(|&v| (v + value_offset) as i32),
            );
        }
        _ => return Err("integer diffusion source requires an integer buffer".into()),
    }
    Ok(())
}

fn write_raw(
    staging: &mut UploadBatch,
    input: &BoundDiffusionInput,
    offset: usize,
    count: usize,
    values: impl Iterator<Item = i64> + Clone,
) -> Result<()> {
    if offset
        .checked_add(count)
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed diffusion values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed diffusion byte offset overflow")?;
    match input.dtype {
        Dtype::Int64 => staging.i64(&input.binding.buffer, byte_offset, values),
        Dtype::Int32 => {
            if values.clone().any(|v| i32::try_from(v).is_err()) {
                return Err("diffusion input value exceeds int32".into());
            }
            staging.i32(&input.binding.buffer, byte_offset, values.map(|v| v as i32));
        }
        _ => return Err("integer diffusion source requires an integer buffer".into()),
    }
    Ok(())
}

/// Prepared request submitted to [`DiffusionRuntime`] or unified [`ModelRuntime`].
#[derive(Clone, Debug)]
pub struct DiffusionRequest {
    pub prompt_tokens: Vec<u32>,
    pub prompt_positions: Vec<[i64; 3]>,
    pub vision_token_indices: Vec<i32>,
    pub vision_images: Vec<PreparedImageInput>,
    pub resolution_index: usize,
    pub total_steps: u32,
    pub seed: u64,
    pub core_parameters: CoreParameters,
}

/// Decoded `uint8[H, W, C]` (`C = 3` RGB8 or `C = 4` RGBA8) image bytes produced by a `DiffusionDecode` graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub bytes: Vec<u8>,
}

/// Decoded planar `float32[C, S]` audio read back alongside a video decode output.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: u8,
    pub planar: Vec<f32>,
}

/// Rank-0 NVENC-encoded H.264 clip plus optional co-emitted planar audio produced by `DiffusionDecode`.
#[derive(Clone, Debug)]
pub struct DecodedVideo {
    pub clip: tinymp4::EncodedH264Clip,
    pub audio: Option<DecodedAudio>,
}

/// Progress and completion events delivered for one image or video generation item.
#[derive(Debug)]
pub enum DiffusionEvent {
    Progress { step: u32, total_steps: u32 },
    Completed(DecodedImage),
    CompletedVideo(DecodedVideo),
    Error(Error),
}

/// Handle for one child image generation item. Dropping it cancels unfinished work.
pub struct DiffusionGeneration {
    pub events: async_mpsc::Receiver<DiffusionEvent>,
    _capacity: Option<Arc<OwnedSemaphorePermit>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
}

impl DiffusionGeneration {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn failure(&self) -> Error {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "diffusion worker closed without completing the image",
                )
            })
    }
}

impl Drop for DiffusionGeneration {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub(super) struct IncomingDiffusion {
    _capacity: Option<Arc<OwnedSemaphorePermit>>,
    pub(super) request: DiffusionRequest,
    events: async_mpsc::Sender<DiffusionEvent>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
}

impl IncomingDiffusion {
    pub(super) fn cancelled_handle(&self) -> Arc<AtomicBool> {
        self.cancelled.clone()
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.events.is_closed()
    }

    pub(super) fn emit(&self, event: DiffusionEvent) {
        let _ = self.events.try_send(event);
    }

    pub(super) fn fail(&self, error: Error) {
        let mut guard = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(error.clone());
        }
        drop(guard);
        self.emit(DiffusionEvent::Error(error));
    }
}

pub(super) struct ActiveDiffusion {
    pub(super) handle: RequestHandle,
    pub(super) incoming: IncomingDiffusion,
    pub(super) image_slot: Option<usize>,
    pub(super) next_image: usize,
    pub(super) prepared_image: Option<ProcessedImages>,
}

pub(super) fn validate_diffusion_requests(
    catalog: &DiffusionCatalog,
    config: &ModelConfig,
    requests: &[DiffusionRequest],
) -> Result<()> {
    let max_prompt = catalog
        .max_prompt_tokens()
        .min(config.limits.max_sequence_tokens);
    let vision = &config.contract.vision;
    for req in requests {
        if catalog.resolution(req.resolution_index).is_none() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "requested image resolution is not prepared by this model core",
            ));
        }
        if req.total_steps < catalog.min_steps || req.total_steps > catalog.max_steps {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "num_inference_steps {} is outside supported range {}..={}",
                    req.total_steps, catalog.min_steps, catalog.max_steps
                ),
            ));
        }
        if req.prompt_tokens.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "prompt tokenized to zero tokens",
            ));
        }
        if req.prompt_tokens.len() > max_prompt {
            return Err(Error::admission(
                AdmissionError::Context,
                format!("prompt exceeds prepared diffusion token capacity of {max_prompt}"),
            ));
        }
        if !req.prompt_positions.is_empty()
            && req.prompt_positions.len() != req.prompt_tokens.len()
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion prompt_positions length does not match prompt_tokens",
            ));
        }
        if !req.vision_token_indices.is_empty()
            && req.vision_token_indices.len() != req.prompt_tokens.len()
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion vision_token_indices length does not match prompt_tokens",
            ));
        }
        if !req.vision_images.is_empty() {
            if !catalog.supports_vision || !vision.enabled() {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "image editing is not supported by this model core",
                ));
            }
            if vision.max_images > 0 && req.vision_images.len() > vision.max_images {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "input image count {} exceeds maximum of {}",
                        req.vision_images.len(),
                        vision.max_images
                    ),
                ));
            }
            let mut total_features = 0usize;
            for image in &req.vision_images {
                if catalog.vision_graph_for_patches(image.geometry.patches).is_none() {
                    return Err(Error::admission(
                        AdmissionError::Context,
                        format!(
                            "input image patch count {} exceeds prepared vision graph capacity",
                            image.geometry.patches
                        ),
                    ));
                }
                if image.feature_range.end > vision.features_per_request {
                    return Err(Error::admission(
                        AdmissionError::Context,
                        format!(
                            "input image feature range exceeds prepared capacity of {}",
                            vision.features_per_request
                        ),
                    ));
                }
                total_features = total_features
                    .checked_add(image.feature_range.len())
                    .ok_or_else(|| {
                        Error::admission(AdmissionError::Context, "vision feature count overflow")
                    })?;
            }
            if total_features > vision.features_per_request {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "input image features ({total_features}) exceed prepared capacity of {}",
                        vision.features_per_request
                    ),
                ));
            }
            for &idx in &req.vision_token_indices {
                if idx < -1 || (idx >= 0 && (idx as usize) >= vision.features_per_request) {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "diffusion vision token index is out of bounds",
                    ));
                }
            }
        } else if req.vision_token_indices.iter().any(|&idx| idx >= 0) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion vision token index requires input images",
            ));
        }
        config
            .contract
            .validate_core_parameters(&req.core_parameters)
            .map_err(|e| Error::admission(AdmissionError::Invalid, e.to_string()))?;
    }
    Ok(())
}

pub(super) fn build_diffusion_generations(
    requests: Vec<DiffusionRequest>,
    permits: Vec<Arc<OwnedSemaphorePermit>>,
    event_capacity: usize,
) -> (Vec<IncomingDiffusion>, Vec<DiffusionGeneration>) {
    let mut incoming = Vec::with_capacity(requests.len());
    let mut generations = Vec::with_capacity(requests.len());
    for (req, permit) in requests.into_iter().zip(permits) {
        let channel_cap = usize::try_from(req.total_steps)
            .unwrap_or(event_capacity)
            .saturating_add(4)
            .max(event_capacity);
        let (tx, rx) = async_mpsc::channel(channel_cap);
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        incoming.push(IncomingDiffusion {
            _capacity: Some(permit.clone()),
            request: req,
            events: tx,
            cancelled: cancelled.clone(),
            failure: failure.clone(),
        });
        generations.push(DiffusionGeneration {
            events: rx,
            _capacity: Some(permit),
            cancelled,
            failure,
        });
    }
    (incoming, generations)
}

pub(super) fn reap_cancelled_diffusion(
    scheduler: &mut RequestScheduler,
    waiting: &mut VecDeque<IncomingDiffusion>,
    active: &mut [Option<ActiveDiffusion>],
    metrics: &super::metrics::Metrics,
    mut preparing_image: Option<&mut Option<RequestHandle>>,
) -> bool {
    let mut changed = false;
    let mut idx = 0;
    while idx < waiting.len() {
        if waiting[idx].is_cancelled() {
            waiting.remove(idx);
            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            changed = true;
        } else {
            idx += 1;
        }
    }
    for slot in active {
        if let Some(entry) = slot.as_ref()
            && entry.incoming.is_cancelled()
        {
            let entry = slot.take().unwrap();
            if entry.prepared_image.is_some()
                && let Some(preparing) = preparing_image.as_deref_mut()
                && *preparing == Some(entry.handle)
            {
                *preparing = None;
            }
            let _ = scheduler.cancel_diffusion(entry.handle);
            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            changed = true;
        }
    }
    changed
}

pub(super) fn admit_one_diffusion(
    scheduler: &mut RequestScheduler,
    waiting: &mut VecDeque<IncomingDiffusion>,
    active: &mut [Option<ActiveDiffusion>],
    metrics: &super::metrics::Metrics,
    now_ns: u64,
) -> Result<bool> {
    scheduler.advance_to(now_ns)?;
    if !scheduler.has_available_slot() {
        return Ok(false);
    }
    let mut index = 0;
    while index < waiting.len() {
        if waiting[index].is_cancelled() {
            waiting.remove(index);
            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }
        let needs_vision = !waiting[index].request.vision_images.is_empty();
        if needs_vision && !scheduler.has_available_image_slot() {
            index += 1;
            continue;
        }
        let item = waiting.remove(index).unwrap();
        let prompt_tokens = item.request.prompt_tokens.len();
        let vision_patches = item
            .request
            .vision_images
            .iter()
            .map(|img| img.geometry.patches)
            .collect();
        let spec = DiffusionRequestSpec {
            resolution_index: item.request.resolution_index,
            prompt_tokens,
            total_steps: item.request.total_steps,
            vision_patches,
        };
        match scheduler.admit_diffusion(spec) {
            Ok(handle) => {
                let slot = handle.slot as usize;
                let image_slot = scheduler.diffusion_image_slot(handle)?;
                debug_assert!(active[slot].is_none());
                active[slot] = Some(ActiveDiffusion {
                    handle,
                    incoming: item,
                    image_slot,
                    next_image: 0,
                    prepared_image: None,
                });
                metrics.admitted.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
            Err(Error::Admission(AdmissionError::Capacity(_))) => {
                waiting.insert(index, item);
                index += 1;
            }
            Err(error) => {
                item.fail(Error::admission(AdmissionError::Invalid, error.to_string()));
                metrics.failed.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) fn apply_diffusion_completion(
    scheduler: &mut RequestScheduler,
    active: &mut [Option<ActiveDiffusion>],
    metrics: &super::metrics::Metrics,
    mut completion: FrameCompletion,
    now_ns: u64,
) -> Result<()> {
    let timing = completion.timing;
    if completion.records.iter().any(|record| record.reserved != 0) {
        return Err(Error::execution(
            ExecutionError::Completion,
            "non-audio diffusion completion record reserved field must be zero",
        ));
    }
    scheduler.advance_to(now_ns)?;
    let events = scheduler.complete_diffusion(completion.fence, &completion.records, timing)?;
    metrics.replay_completed(now_ns, timing, 0);

    for event in events {
        if event.cancelled {
            continue;
        }
        let slot = event.handle.slot as usize;
        let matches_active = active[slot]
            .as_ref()
            .is_some_and(|a| a.handle == event.handle);
        if !matches_active {
            continue;
        }
        if event.failed {
            let entry = active[slot].take().unwrap();
            let stage = match event.kind {
                GraphKind::Vision => "vision",
                GraphKind::DiffusionEncode => "diffusion_encode",
                GraphKind::DiffusionDenoise => "diffusion_denoise",
                GraphKind::DiffusionDecode => "diffusion_decode",
                _ => "diffusion",
            };
            entry.incoming.fail(Error::execution(
                ExecutionError::Completion,
                format!("{stage} failed on device"),
            ));
            metrics.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        match event.kind {
            GraphKind::Vision => {}
            GraphKind::DiffusionEncode => {
                if let Some(entry) = active[slot].as_mut() {
                    entry.image_slot = None;
                }
            }
            GraphKind::DiffusionDenoise => {
                if let Some(entry) = active[slot].as_ref()
                    && !entry.incoming.is_cancelled()
                {
                    entry.incoming.emit(DiffusionEvent::Progress {
                        step: event.completed_steps,
                        total_steps: event.total_steps,
                    });
                    scheduler.published_diffusion_output(event.handle, completion.fence)?;
                }
            }
            GraphKind::DiffusionDecode => {
                let entry = active[slot].take().unwrap();
                let res_idx = entry.incoming.request.resolution_index;
                let catalog = scheduler
                    .diffusion_catalog()
                    .ok_or("completed diffusion lane lacks a diffusion catalog")?;
                let expected_res = catalog
                    .resolution(res_idx)
                    .ok_or("completed diffusion lane lacks a declared resolution")?;
                let expected_buffer = catalog
                    .output_buffer(res_idx)
                    .ok_or("completed diffusion lane lacks a bound output buffer")?
                    .to_owned();
                if expected_res.is_video() {
                    let encoded = completion
                        .video_outputs
                        .iter()
                        .position(|out| out.buffer_name == expected_buffer)
                        .map(|idx| completion.video_outputs.swap_remove(idx));
                    let Some(encoded) = encoded else {
                        entry.incoming.fail(Error::execution(
                            ExecutionError::Completion,
                            "diffusion_decode completed without bound video output",
                        ));
                        metrics.failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let clip = match encoded.result {
                        Ok(clip) => clip,
                        Err(message) => {
                            entry.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                format!("video NVENC encoding failed: {message}"),
                            ));
                            metrics.failed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };
                    if clip.width != expected_res.width
                        || clip.height != expected_res.height
                        || clip.fps != expected_res.fps()
                        || clip.frames.len() != expected_res.frames() as usize
                    {
                        entry.incoming.fail(Error::execution(
                            ExecutionError::Completion,
                            "diffusion_decode video output geometry does not match requested variant",
                        ));
                        metrics.failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let audio = if let Some(audio_spec) = catalog.audio_output(res_idx).cloned() {
                        let audio_rb = completion
                            .outputs
                            .iter()
                            .position(|out| out.buffer_name == audio_spec.buffer)
                            .map(|idx| completion.outputs.swap_remove(idx));
                        let Some(audio_rb) = audio_rb else {
                            entry.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "diffusion_decode completed without bound audio output readback",
                            ));
                            metrics.failed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let expected_audio_shape = [
                            1,
                            usize::from(audio_spec.channels),
                            audio_spec.samples_per_channel,
                        ];
                        let expected_audio_bytes = usize::from(audio_spec.channels)
                            .checked_mul(audio_spec.samples_per_channel)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or("diffusion audio output byte length overflow")?;
                        if audio_rb.dtype != Dtype::Float32
                            || audio_rb.shape != expected_audio_shape
                            || audio_rb.bytes.len() != expected_audio_bytes
                        {
                            entry.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "diffusion_decode audio layout does not match declared contract",
                            ));
                            metrics.failed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let planar: Vec<f32> = audio_rb
                            .bytes
                            .chunks_exact(4)
                            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                            .collect();
                        Some(DecodedAudio {
                            sample_rate: audio_spec.sample_rate,
                            channels: audio_spec.channels,
                            planar,
                        })
                    } else {
                        None
                    };
                    if entry.incoming.is_cancelled() {
                        metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                    } else {
                        entry
                            .incoming
                            .emit(DiffusionEvent::CompletedVideo(DecodedVideo { clip, audio }));
                        metrics.completed.fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
                let expected_channels = expected_res.channels() as usize;
                let expected_bytes = (expected_res.width as usize)
                    .checked_mul(expected_res.height as usize)
                    .and_then(|px| px.checked_mul(expected_channels))
                    .ok_or("diffusion output image byte length overflow")?;
                let readback = completion
                    .outputs
                    .iter()
                    .position(|out| out.buffer_name == expected_buffer)
                    .map(|idx| completion.outputs.swap_remove(idx));
                let Some(readback) = readback else {
                    entry.incoming.fail(Error::execution(
                        ExecutionError::Completion,
                        "diffusion_decode completed without bound image output readback",
                    ));
                    metrics.failed.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let expected_shape = [
                    1,
                    expected_res.height as usize,
                    expected_res.width as usize,
                    expected_channels,
                ];
                if readback.dtype != Dtype::Uint8
                    || readback.shape != expected_shape
                    || readback.bytes.len() != expected_bytes
                {
                    entry.incoming.fail(Error::execution(
                        ExecutionError::Completion,
                        "diffusion_decode output layout does not match requested resolution",
                    ));
                    metrics.failed.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if entry.incoming.is_cancelled() {
                    metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                } else {
                    entry.incoming.emit(DiffusionEvent::Completed(DecodedImage {
                        width: expected_res.width,
                        height: expected_res.height,
                        channels: expected_res.channels(),
                        bytes: readback.bytes,
                    }));
                    metrics.completed.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn fail_diffusion_queues(
    waiting: &mut VecDeque<IncomingDiffusion>,
    active: &mut [Option<ActiveDiffusion>],
    metrics: &super::metrics::Metrics,
    error: &Error,
) {
    while let Some(item) = waiting.pop_front() {
        if !item.is_cancelled() {
            item.fail(error.clone());
            metrics.failed.fetch_add(1, Ordering::Relaxed);
        }
    }
    for slot in active {
        if let Some(entry) = slot.take()
            && !entry.incoming.is_cancelled()
        {
            entry.incoming.fail(error.clone());
            metrics.failed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn submit_diffusion_plan<F>(
    scheduler: &mut RequestScheduler,
    plan: &crate::scheduler::DiffusionPlan,
    fence: Fence,
    config: &ModelConfig,
    catalog: &DiffusionCatalog,
    active: &mut [Option<ActiveDiffusion>],
    preparing_image: &mut Option<RequestHandle>,
    vision_inputs: Option<&mut crate::model::Inputs>,
    diffusion_inputs: &mut DiffusionInputs,
    metrics: &super::metrics::Metrics,
    submit_step: F,
) -> Result<()>
where
    F: FnOnce(usize, &[Upload<'_>], bool, bool) -> Result<Option<Fence>>,
{
    if plan.step.kind == GraphKind::Vision {
        let slot = plan.step.lanes[0].slot;
        let handle = plan.step.lanes[0].handle;
        let token_capacity = catalog
            .vision_entry(plan.step.graph_index)
            .ok_or("diffusion vision plan references an unknown vision graph")?
            .token_capacity;
        let active_diff = active
            .get_mut(slot)
            .and_then(Option::as_mut)
            .filter(|active| active.handle == handle)
            .ok_or("missing active diffusion vision request")?;
        let image_slot = active_diff
            .image_slot
            .ok_or("diffusion vision request lacks an image feature slot")?;
        let image_index = active_diff.next_image;
        let destination_feature_offset = active_diff
            .incoming
            .request
            .vision_images
            .get(image_index)
            .ok_or("missing diffusion vision image")?
            .feature_range
            .start;
        let prepared = active_diff
            .prepared_image
            .as_ref()
            .ok_or("missing prepared diffusion vision inputs")?;
        let vision_inputs = vision_inputs.ok_or("diffusion vision packer is not initialized")?;
        vision_inputs.pack_vision_step(
            token_capacity,
            config,
            handle,
            image_slot,
            prepared,
            0,
            destination_feature_offset,
        )?;
        scheduler.commit_diffusion(plan, fence)?;
        active_diff.prepared_image = None;
        active_diff.next_image += 1;
        *preparing_image = None;
        scheduler.diffusion_conditioned_inputs_ready(handle, false)?;
        let uploads = vision_inputs.uploads();
        let submitted = submit_step(
            plan.step.graph_index,
            &uploads,
            plan.step.requires_empty_queue,
            plan.step.blocks_following,
        )?;
        if submitted != Some(fence) {
            return Err("executor refused a reserved diffusion vision submission".into());
        }
        metrics.launched(plan.step.kind);
        return Ok(());
    }
    diffusion_inputs.pack_active(&plan.step, active, catalog)?;
    scheduler.commit_diffusion(plan, fence)?;
    let uploads = diffusion_inputs.uploads();
    let submitted = submit_step(
        plan.step.graph_index,
        &uploads,
        plan.step.requires_empty_queue,
        plan.step.blocks_following,
    )?;
    if submitted != Some(fence) {
        return Err("executor refused a reserved diffusion submission".into());
    }
    metrics.launched(plan.step.kind);
    Ok(())
}

/// Graph execution surface used by the diffusion worker thread.
pub(crate) trait DiffusionExecutor: 'static {
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn park(&self) -> bool;
    fn outstanding(&self) -> usize;
    fn is_multi_host(&self) -> bool;
    fn has_async_transfers(&self) -> bool;
    fn synchronize_idle(&self) -> Result<()>;
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()>;
    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>>;
    fn close(&mut self) -> Shutdown;
}

impl DiffusionExecutor for RankExecutor {
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        RankExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }

    fn next_fence(&self) -> Result<Fence> {
        RankExecutor::next_fence(self)
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        RankExecutor::submit_step(self, graph, uploads, requires_empty_queue, blocks_following)
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        RankExecutor::poll(self)
    }

    fn park(&self) -> bool {
        RankExecutor::park(self)
    }

    fn outstanding(&self) -> usize {
        RankExecutor::outstanding(self)
    }

    fn is_multi_host(&self) -> bool {
        RankExecutor::is_multi_host(self)
    }

    fn has_async_transfers(&self) -> bool {
        RankExecutor::manifest(self).async_transfers.is_some()
    }

    fn synchronize_idle(&self) -> Result<()> {
        RankExecutor::synchronize_idle(self)
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        RankExecutor::validate_peers_sleep(self, level)
    }

    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>> {
        RankExecutor::sleep_peers(self, level, timeout)
    }

    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>> {
        RankExecutor::downgrade_peers(self, timeout)
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>> {
        RankExecutor::wake_peers(self, current_level, timeout)
    }

    fn close(&mut self) -> Shutdown {
        RankExecutor::close(self)
    }
}

const SLEEP_PHASE_MASK: u64 = 0b11;
const SLEEP_PHASE_AWAKE: u64 = 0;
const SLEEP_PHASE_TRANSITIONING: u64 = 1;
const SLEEP_PHASE_SLEEPING: u64 = 2;

/// Advance the versioned `(generation << 2) | phase` word atomically so readers cannot
/// suffer ABA across a complete sleep -> wake cycle.
fn set_sleep_phase(word: &AtomicU64, target: u64) {
    let masked = target & SLEEP_PHASE_MASK;
    let mut prev = word.load(Ordering::Acquire);
    loop {
        let next_gen = (prev >> 2).wrapping_add(1);
        let next = (next_gen << 2) | masked;
        match word.compare_exchange_weak(prev, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(actual) => prev = actual,
        }
    }
}

fn require_sleep_controller(
    slot: &OnceLock<Arc<dyn SleepController>>,
) -> Result<Arc<dyn SleepController>> {
    slot.get().cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "VMM GPU sleep is not configured for this runtime",
        )
    })
}

/// Evaluate transfer health coherently against the versioned sleep phase word.
/// If a strict awake check fails while a sleep/wake transition advances the phase
/// generation, retry against the updated phase rather than reporting a spurious outage.
fn check_transfer_health_with_phase(
    phase_word: &AtomicU64,
    mut check_strict: impl FnMut() -> bool,
    mut check_fatal_only: impl FnMut() -> bool,
) -> bool {
    loop {
        let before = phase_word.load(Ordering::Acquire);
        if (before & SLEEP_PHASE_MASK) != SLEEP_PHASE_AWAKE {
            return check_fatal_only();
        }
        if check_strict() {
            return true;
        }
        let after = phase_word.load(Ordering::Acquire);
        if after == before {
            return false;
        }
    }
}

/// Serializes request enqueueing with the sleep-drain cutoff so every accepted request
/// is guaranteed to be visible in `receiver` before drain begins, and no new request can
/// slip past the cutoff while draining or sleeping.
struct DiffusionAdmissionGate {
    accepting: bool,
    sender: mpsc::SyncSender<Vec<IncomingDiffusion>>,
}

/// Enters `SLEEP_PHASE_TRANSITIONING` and fails closed (staying in `Transitioning`) if
/// dropped on a fatal error or panic without an explicit `commit` or `rollback`.
struct PhaseTransitionGuard<'a> {
    phase: &'a AtomicU64,
    rollback_to: u64,
}

impl<'a> PhaseTransitionGuard<'a> {
    fn enter(phase: &'a AtomicU64, rollback_to: u64) -> Self {
        set_sleep_phase(phase, SLEEP_PHASE_TRANSITIONING);
        Self { phase, rollback_to }
    }

    fn commit(self, target: u64) {
        set_sleep_phase(self.phase, target);
    }

    fn rollback(self) {
        set_sleep_phase(self.phase, self.rollback_to);
    }
}

/// Pauses direct request admission and fails closed (staying paused) if dropped on a
/// fatal error or panic without an explicit `reopen()` after a recoverable rejection.
struct AdmissionPauseGuard {
    gate: Arc<Mutex<DiffusionAdmissionGate>>,
}

impl AdmissionPauseGuard {
    fn pause(gate: Arc<Mutex<DiffusionAdmissionGate>>) -> Self {
        gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = false;
        Self { gate }
    }

    fn reopen(self) {
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = true;
    }
}

enum DiffusionAdminCommand {
    Sleep {
        level: SleepLevel,
        timeout: Duration,
        reply: mpsc::SyncSender<Result<super::runtime::SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<super::runtime::WakeReport>>),
}

struct DiffusionWorker {
    config: Arc<ModelConfig>,
    scheduler: DiffusionScheduler,
    inputs: DiffusionInputs,
    vision_inputs: Option<crate::model::Inputs>,
    receiver: mpsc::Receiver<Vec<IncomingDiffusion>>,
    admission_gate: Arc<Mutex<DiffusionAdmissionGate>>,
    admin_rx: mpsc::Receiver<DiffusionAdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    metrics: Arc<super::metrics::Metrics>,
    sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
    sleep_state: Arc<Mutex<SleepStatus>>,
    sleep_phase: Arc<AtomicU64>,
    catalog: DiffusionCatalog,
    waiting: VecDeque<IncomingDiffusion>,
    active: Vec<Option<ActiveDiffusion>>,
    image_preparation: Option<super::runtime::ImagePreparation>,
    preparing_image: Option<RequestHandle>,
    image_preparation_cursor: usize,
}

impl DiffusionWorker {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: Arc<ModelConfig>,
        scheduler: DiffusionScheduler,
        inputs: DiffusionInputs,
        vision_inputs: Option<crate::model::Inputs>,
        receiver: mpsc::Receiver<Vec<IncomingDiffusion>>,
        admission_gate: Arc<Mutex<DiffusionAdmissionGate>>,
        admin_rx: mpsc::Receiver<DiffusionAdminCommand>,
        stop: Arc<AtomicBool>,
        healthy: Arc<AtomicBool>,
        metrics: Arc<super::metrics::Metrics>,
        sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
        sleep_state: Arc<Mutex<SleepStatus>>,
        sleep_phase: Arc<AtomicU64>,
    ) -> Self {
        let catalog = scheduler.catalog().clone();
        let slots = catalog.state_rows;
        let image_preparation = catalog
            .supports_vision
            .then(|| super::runtime::ImagePreparation::new(None));
        let mut active = Vec::with_capacity(slots);
        active.resize_with(slots, || None);
        Self {
            config,
            scheduler,
            inputs,
            vision_inputs,
            receiver,
            admission_gate,
            admin_rx,
            stop,
            healthy,
            metrics,
            sleep_controller,
            sleep_state,
            sleep_phase,
            catalog,
            waiting: VecDeque::new(),
            active,
            image_preparation,
            preparing_image: None,
            image_preparation_cursor: 0,
        }
    }

    fn sleeping_level(&self) -> Option<SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| SleepLevel::from_u8(level).ok())
    }

    fn set_sleep_status(&self, status: SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn update_metrics(&self) {
        self.metrics.diffusion_scheduler(
            self.scheduler.active_count(),
            self.scheduler.free_slots(),
            self.scheduler.retiring_count(),
        );
        self.metrics
            .pending
            .store(self.waiting.len() as u64, Ordering::Relaxed);
    }

    fn check_async_transfers(&self) -> Result<()> {
        for health in &self.metrics.async_transfer_health {
            health.check()?;
        }
        #[cfg(feature = "runtime-core")]
        if let Some(channels) = self.metrics.async_transfers.get() {
            for channel in channels {
                crate::async_transfer::validate_channel_health(
                    channel.name(),
                    channel.rank(),
                    channel.state(),
                    channel.fatal_error(),
                )?;
            }
        }
        Ok(())
    }

    fn drain_incoming(&mut self) -> ControlFlow<(), bool> {
        let mut received = false;
        loop {
            match self.receiver.try_recv() {
                Ok(batch) => {
                    received = true;
                    for item in batch {
                        if item.is_cancelled() {
                            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                        } else {
                            self.waiting.push_back(item);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return ControlFlow::Continue(received),
                Err(mpsc::TryRecvError::Disconnected) => return ControlFlow::Break(()),
            }
        }
    }

    fn complete_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        loop {
            let Some(worker) = self.image_preparation.as_ref() else {
                break;
            };
            let result = match worker.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("image preparation worker disconnected".into());
                }
            };
            let (handle, prepared) = result;
            let slot = handle.slot as usize;
            if let Some(active) = self
                .active
                .get_mut(slot)
                .and_then(Option::as_mut)
                .filter(|active| active.handle == handle)
            {
                match prepared {
                    Ok(Some(images)) => {
                        active.prepared_image = Some(images);
                        self.scheduler
                            .diffusion_conditioned_inputs_ready(handle, true)?;
                    }
                    Ok(None) => {
                        self.preparing_image = None;
                    }
                    Err(error) => {
                        self.preparing_image = None;
                        let _ = self.scheduler.cancel(handle);
                        let removed = self.active[slot].take().unwrap();
                        removed.incoming.fail(error);
                        self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                if self.preparing_image == Some(handle) {
                    self.preparing_image = None;
                }
                continue;
            }
            progress = true;
        }
        Ok(progress)
    }

    fn start_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        if self.preparing_image.is_none()
            && let Some(preparation) = &self.image_preparation
        {
            let total_slots = self.active.len();
            if total_slots == 0 {
                return Ok(false);
            }
            for offset in 0..total_slots {
                let slot = (self.image_preparation_cursor + offset) % total_slots;
                let Some(active) = self.active[slot].as_ref() else {
                    continue;
                };
                if !self.scheduler.diffusion_awaits_vision(active.handle)
                    || active.prepared_image.is_some()
                {
                    continue;
                }
                let Some(image) = active.incoming.request.vision_images.get(active.next_image)
                else {
                    continue;
                };
                let handle = active.handle;
                let job = (handle, image.clone(), active.incoming.cancelled_handle());
                match preparation.try_send(job) {
                    Ok(()) => {
                        self.preparing_image = Some(handle);
                        self.image_preparation_cursor = (slot + 1) % total_slots;
                        progress = true;
                        break;
                    }
                    Err(mpsc::TrySendError::Full(_)) => break,
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return Err("image preparation worker disconnected".into());
                    }
                }
            }
        }
        Ok(progress)
    }

    fn reap_cancelled(&mut self) -> bool {
        reap_cancelled_diffusion(
            self.scheduler.as_request_scheduler_mut(),
            &mut self.waiting,
            &mut self.active,
            &self.metrics,
            Some(&mut self.preparing_image),
        )
    }

    fn admit_waiting(&mut self, now_ns: u64) -> Result<bool> {
        let mut admitted_any = false;
        while admit_one_diffusion(
            self.scheduler.as_request_scheduler_mut(),
            &mut self.waiting,
            &mut self.active,
            &self.metrics,
            now_ns,
        )? {
            admitted_any = true;
        }
        Ok(admitted_any)
    }

    fn poll_completions<E: DiffusionExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let mut progressed = false;
        while let Some(completion) = executor.poll()? {
            progressed = true;
            let now_ns = super::observation::monotonic_ns();
            apply_diffusion_completion(
                self.scheduler.as_request_scheduler_mut(),
                &mut self.active,
                &self.metrics,
                completion,
                now_ns,
            )?;
        }
        Ok(progressed)
    }

    fn submit_ready<E: DiffusionExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let mut submitted_any = false;
        loop {
            let now_ns = super::observation::monotonic_ns();
            self.scheduler.advance_to(now_ns)?;
            let Some(plan) = self.scheduler.plan(now_ns) else {
                break;
            };
            if !executor.can_submit_step(
                plan.step.graph_index,
                plan.step.requires_empty_queue,
                plan.step.blocks_following,
            ) {
                break;
            }
            let fence = executor.next_fence()?;
            submit_diffusion_plan(
                self.scheduler.as_request_scheduler_mut(),
                &plan,
                fence,
                &self.config,
                &self.catalog,
                &mut self.active,
                &mut self.preparing_image,
                self.vision_inputs.as_mut(),
                &mut self.inputs,
                &self.metrics,
                |graph, uploads, requires_empty_queue, blocks_following| {
                    executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
                },
            )?;
            submitted_any = true;
        }
        Ok(submitted_any)
    }

    fn poll_admin_command<E: DiffusionExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let command = match self.admin_rx.try_recv() {
            Ok(command) => command,
            Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                return Ok(false);
            }
        };
        self.handle_admin_command(executor, command)?;
        Ok(true)
    }

    fn finish_admin_reply<T: Clone>(
        &self,
        reply: mpsc::SyncSender<Result<T>>,
        outcome: std::thread::Result<Result<T>>,
    ) -> Result<()> {
        let result = match outcome {
            Ok(result) => result,
            Err(_) => Err(Error::execution(
                ExecutionError::Worker,
                "native diffusion worker panicked during admin command",
            )),
        };
        let fatal = result
            .as_ref()
            .err()
            .is_some_and(|error| !matches!(error, Error::Admission(_)));
        // Clear worker health BEFORE sending or dropping a fatal reply so HTTP handlers
        // and direct callers never observe stale healthy=true after a partial transition.
        if fatal {
            self.healthy.store(false, Ordering::Release);
        }
        let _ = reply.send(result.clone());
        if fatal {
            result.map(|_| ())
        } else {
            Ok(())
        }
    }

    fn handle_admin_command<E: DiffusionExecutor>(
        &mut self,
        executor: &mut E,
        command: DiffusionAdminCommand,
    ) -> Result<()> {
        match command {
            DiffusionAdminCommand::Sleep {
                level,
                timeout,
                reply,
            } => {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.handle_sleep(executor, level, timeout)
                }));
                self.finish_admin_reply(reply, outcome)
            }
            DiffusionAdminCommand::Wake(reply) => {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.handle_wake(executor)
                }));
                self.finish_admin_reply(reply, outcome)
            }
        }
    }

    fn commit_sleep_outcome(
        &self,
        level: SleepLevel,
        local: SleepOutcome,
        peer: Option<SleepOutcome>,
        transition: PhaseTransitionGuard<'_>,
    ) -> super::runtime::SleepReport {
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        });
        transition.commit(SLEEP_PHASE_SLEEPING);
        super::runtime::SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: 0,
            evicted_pages: 0,
        }
    }

    fn handle_sleep<E: DiffusionExecutor>(
        &mut self,
        executor: &mut E,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<super::runtime::SleepReport> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        if executor.is_multi_host() && executor.has_async_transfers() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "GPU sleep for cores declaring Execution.async_transfers is unsupported on multi-host distributed clusters because wake-time startup tuning replay is not yet coordinated across hosts",
            ));
        }
        if let Some(current) = self.sleeping_level() {
            if current == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(super::runtime::SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                });
            }
            if current == SleepLevel::Level2 && level == SleepLevel::Level1 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            // Level 1 -> Level 2 downgrade while already sleeping.
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let transition =
                PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
            let local = match controller.sleep(level) {
                Ok(local) => local,
                Err(err) => {
                    if matches!(err, Error::Admission(_)) {
                        transition.rollback();
                    }
                    return Err(err);
                }
            };
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            return Ok(self.commit_sleep_outcome(level, local, peer, transition));
        }
        controller.validate(level)?;
        let started = Instant::now();
        // Close direct request admission atomically with the enqueue lock before draining so
        // every request accepted before cutoff completes and no new work can enter during drain.
        // Admission stays closed by default on fatal errors or panics and reopens only on an
        // explicit recoverable rejection or successful rollback.
        let admission_pause = AdmissionPauseGuard::pause(self.admission_gate.clone());
        let drain_result: Result<()> = (|| {
            if self.drain_incoming().is_break() {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "prepared diffusion runtime is stopping",
                ));
            }
            self.reap_cancelled();
            // Drain all queued/active diffusion requests, image preprocessing, and in-flight frames
            // before touching VMM mappings. AsyncTransfer checks stay strict while frames run.
            while !self.waiting.is_empty()
                || self.active.iter().any(Option::is_some)
                || self.scheduler.has_active_or_queued()
                || self.preparing_image.is_some()
                || executor.outstanding() > 0
            {
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "prepared diffusion runtime is stopping",
                    ));
                }
                if started.elapsed() >= timeout {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "timed out waiting for active requests to drain before sleep",
                    ));
                }
                self.check_async_transfers()?;
                let mut progressed = self.complete_image_preparation()?;
                let ControlFlow::Continue(received) = self.drain_incoming() else {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "prepared diffusion runtime is stopping",
                    ));
                };
                progressed |= received;
                progressed |= self.reap_cancelled();
                progressed |= self.poll_completions(executor)?;
                let now_ns = super::observation::monotonic_ns();
                progressed |= self.admit_waiting(now_ns)?;
                progressed |= self.start_image_preparation()?;
                progressed |= self.submit_ready(executor)?;
                self.update_metrics();
                if !progressed {
                    if executor.outstanding() > 0 {
                        if !executor.park() {
                            std::hint::spin_loop();
                        }
                        thread::yield_now();
                    } else {
                        let remaining = timeout.saturating_sub(started.elapsed());
                        if !remaining.is_zero() {
                            thread::sleep(Duration::from_millis(1).min(remaining));
                        }
                    }
                }
            }
            self.update_metrics();
            executor.validate_peers_sleep(level)?;
            executor.synchronize_idle()?;
            Ok(())
        })();
        if let Err(err) = drain_result {
            if matches!(err, Error::Admission(_)) {
                admission_pause.reopen();
            }
            return Err(err);
        }
        let transition = PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_AWAKE);
        let peer = match executor.sleep_peers(level, timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some()
                        && let Err(wake_err) = executor.wake_peers(level, Duration::from_secs(600))
                    {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                            ),
                        ));
                    }
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        Ok(self.commit_sleep_outcome(level, local, peer, transition))
    }

    fn handle_wake<E: DiffusionExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<super::runtime::WakeReport> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        let Some(current_level) = self.sleeping_level() else {
            return Ok(super::runtime::WakeReport { restored_bytes: 0 });
        };
        super::runtime::check_async_transfers_fatal_only(&self.metrics)?;
        let wake_timeout = Duration::from_secs(600);
        let transition =
            PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
        let peer = match executor.wake_peers(current_level, wake_timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some()
                        && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                    {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                            ),
                        ));
                    }
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        self.set_sleep_status(SleepStatus::default());
        transition.commit(SLEEP_PHASE_AWAKE);
        self.admission_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .accepting = true;
        Ok(super::runtime::WakeReport { restored_bytes })
    }

    fn sleep_step<E: DiffusionExecutor>(&mut self, executor: &mut E) -> Result<ControlFlow<()>> {
        super::runtime::check_async_transfers_fatal_only(&self.metrics)?;
        // Reject any stray requests queued concurrently while sleeping.
        loop {
            match self.receiver.try_recv() {
                Ok(batch) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for item in batch {
                        if item.is_cancelled() {
                            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                        } else {
                            item.fail(err.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Ok(ControlFlow::Break(())),
            }
        }
        match self.admin_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(command) => {
                // Delegate to handle_admin_command so check_async_transfers_fatal_only runs
                // inside finish_admin_reply and surfaces the underlying ExecutionError rather
                // than dropping the reply sender.
                self.handle_admin_command(executor, command)?;
                Ok(ControlFlow::Continue(()))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(ControlFlow::Continue(())),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(ControlFlow::Break(())),
        }
    }

    fn run<E: DiffusionExecutor>(&mut self, executor: &mut E) -> Result<()> {
        while !self.stop.load(Ordering::Acquire) {
            if self.sleeping_level().is_some() {
                if self.sleep_step(executor)?.is_break() {
                    return Ok(());
                }
                continue;
            }
            self.check_async_transfers()?;
            if self.poll_admin_command(executor)?
                && (self.sleeping_level().is_some() || self.stop.load(Ordering::Acquire))
            {
                continue;
            }
            let mut progressed = self.complete_image_preparation()?;
            let ControlFlow::Continue(received) = self.drain_incoming() else {
                return Ok(());
            };
            progressed |= received;
            progressed |= self.reap_cancelled();
            progressed |= self.poll_completions(executor)?;
            let now_ns = super::observation::monotonic_ns();
            progressed |= self.admit_waiting(now_ns)?;
            progressed |= self.start_image_preparation()?;
            progressed |= self.submit_ready(executor)?;
            self.update_metrics();

            if progressed {
                continue;
            }
            if executor.outstanding() > 0 {
                if !executor.park() {
                    thread::sleep(Duration::from_micros(50));
                }
            } else if self.waiting.is_empty()
                && !self.scheduler.has_active_or_queued()
                && self.preparing_image.is_none()
            {
                match self.receiver.recv_timeout(Duration::from_millis(5)) {
                    Ok(batch) => {
                        for item in batch {
                            if item.is_cancelled() {
                                self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            } else {
                                self.waiting.push_back(item);
                            }
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                thread::sleep(Duration::from_micros(50));
            }
        }
        Ok(())
    }

    fn fail_all(&mut self, error: &Error) {
        while let Ok(batch) = self.receiver.try_recv() {
            for item in batch {
                if !item.is_cancelled() {
                    item.fail(error.clone());
                    self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        fail_diffusion_queues(&mut self.waiting, &mut self.active, &self.metrics, error);
    }
}

/// Native single-worker runtime driving `DiffusionScheduler` over prepared diffusion graphs.
pub struct DiffusionRuntime {
    admission_gate: Arc<Mutex<DiffusionAdmissionGate>>,
    admin_tx: mpsc::SyncSender<DiffusionAdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    config: Arc<ModelConfig>,
    catalog: Arc<DiffusionCatalog>,
    capabilities: Arc<CoreCapabilities>,
    event_capacity: usize,
    capacity: Arc<Semaphore>,
    thread: Mutex<Option<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
    sleep_state: Arc<Mutex<SleepStatus>>,
    sleep_phase: Arc<AtomicU64>,
}

fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
}

struct PreparedDiffusionStartup {
    config: Arc<ModelConfig>,
    catalog: Arc<DiffusionCatalog>,
    capabilities: Arc<CoreCapabilities>,
    scheduler: DiffusionScheduler,
    inputs: DiffusionInputs,
    vision_inputs: Option<crate::model::Inputs>,
    metrics: Arc<super::metrics::Metrics>,
    queue_capacity: usize,
    event_capacity: usize,
}

impl DiffusionRuntime {
    /// # Safety
    /// Prepared graphs, contexts, buffers, and peer allocations must remain
    /// exclusive and retained until confirmed drain, including when startup
    /// returns `StartFailure { drained: false, .. }`.
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        peers: Option<RankPeers>,
        policy: DiffusionPolicyConfig,
    ) -> std::result::Result<Self, super::StartFailure> {
        let persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(PersistentWorkerDescriptor::reader);
        let async_transfer_health = collect_async_transfer_health(&manifest, peers.as_ref());
        let prepared = Self::prepare_startup(
            &manifest,
            config,
            queue_capacity,
            event_capacity,
            policy,
            persistent_worker,
            async_transfer_health,
        )?;
        Self::spawn_worker(prepared, move || unsafe { RankExecutor::new(manifest, peers) })
    }

    #[cfg(test)]
    pub(crate) fn start_with_executor<E, F>(
        manifest: &ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        policy: DiffusionPolicyConfig,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: DiffusionExecutor,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        let prepared = Self::prepare_startup(
            manifest,
            config,
            queue_capacity,
            event_capacity,
            policy,
            None,
            Vec::new(),
        )?;
        Self::spawn_worker(prepared, make_executor)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_startup(
        manifest: &ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        policy: DiffusionPolicyConfig,
        persistent_worker: Option<crate::execution::PersistentWorkerReader>,
        async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
    ) -> std::result::Result<PreparedDiffusionStartup, super::StartFailure> {
        crate::model::catalog::validate(&config, manifest)?;
        super::observation::initialize_clock();
        if queue_capacity == 0 || queue_capacity > 1024 || !(2..=4096).contains(&event_capacity) {
            return Err("invalid native request/event queue capacity".into());
        }
        let capabilities = CoreCapabilities::from_contract(&config.contract, manifest)?;
        let catalog = DiffusionCatalog::from_contract(manifest, &config.contract)?
            .with_max_active(config.limits.max_active)?;
        let scheduler = DiffusionScheduler::new(catalog.clone(), policy)?;
        let inputs = DiffusionInputs::new(&config, manifest)?;
        let vision_inputs = if config.contract.vision.enabled() {
            Some(crate::model::Inputs::new(&config, manifest)?)
        } else {
            None
        };
        let mut metrics = super::metrics::Metrics::new(
            0,
            0,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        );
        metrics.persistent_worker = persistent_worker;
        metrics.async_transfer_health = async_transfer_health;
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        Ok(PreparedDiffusionStartup {
            config: Arc::new(config),
            catalog: Arc::new(catalog),
            capabilities: Arc::new(capabilities),
            scheduler,
            inputs,
            vision_inputs,
            metrics,
            queue_capacity,
            event_capacity,
        })
    }

    fn spawn_worker<E, F>(
        prepared: PreparedDiffusionStartup,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: DiffusionExecutor,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        let PreparedDiffusionStartup {
            config,
            catalog,
            capabilities,
            scheduler,
            inputs,
            vision_inputs,
            metrics,
            queue_capacity,
            event_capacity,
        } = prepared;
        let capacity = Arc::new(Semaphore::new(queue_capacity + config.limits.max_active));
        let (sender, receiver) = mpsc::sync_channel(queue_capacity);
        let admission_gate = Arc::new(Mutex::new(DiffusionAdmissionGate {
            accepting: true,
            sender,
        }));
        let (admin_tx, admin_rx) = mpsc::sync_channel(4);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>> = Arc::new(OnceLock::new());
        let sleep_state = Arc::new(Mutex::new(SleepStatus::default()));
        let sleep_phase = Arc::new(AtomicU64::new(SLEEP_PHASE_AWAKE));

        let worker_config = config.clone();
        let worker_admission_gate = admission_gate.clone();
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_finished = finished.clone();
        let worker_metrics = metrics.clone();
        let worker_sleep_controller = sleep_controller.clone();
        let worker_sleep_state = sleep_state.clone();
        let worker_sleep_phase = sleep_phase.clone();

        let thread = thread::Builder::new()
            .name("flare-diffusion".into())
            .spawn(move || {
                let mut executor = match make_executor() {
                    Ok(executor) => executor,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        let (lock, signal) = &*worker_finished;
                        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        signal.notify_all();
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                let mut worker = DiffusionWorker::new(
                    worker_config,
                    scheduler,
                    inputs,
                    vision_inputs,
                    receiver,
                    worker_admission_gate,
                    admin_rx,
                    worker_stop,
                    worker_health.clone(),
                    worker_metrics.clone(),
                    worker_sleep_controller,
                    worker_sleep_state,
                    worker_sleep_phase,
                );
                // Narrow affinity only after RankExecutor and vision preparation have started
                // so background workers keep the full process cpuset.
                flare_eos::prefer_high_capacity_cpus();
                worker.update_metrics();
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));

                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&mut executor)
                }));
                worker_health.store(false, Ordering::Release);
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error),
                    Err(_) => Some(Error::execution(
                        ExecutionError::Worker,
                        "native diffusion worker panicked",
                    )),
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "diffusion runtime stopped")
                });
                worker.fail_all(&final_error);
                worker.image_preparation = None;
                let mut shutdown = executor.close();
                super::runtime::apply_sleep_undrained_shutdown(
                    &mut shutdown,
                    worker.sleep_controller.get(),
                );
                if shutdown.drained {
                    let _ = worker.scheduler.release_after_shutdown(true);
                    worker.update_metrics();
                }
                worker_metrics.pending.store(0, Ordering::Relaxed);
                if shutdown.error.is_none() {
                    shutdown.error = error;
                }
                let (lock, signal) = &*worker_finished;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                signal.notify_all();
                shutdown
            })
            .map_err(|error| {
                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start diffusion worker: {error}"),
                    error,
                )))
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                admission_gate,
                admin_tx,
                stop,
                healthy,
                config,
                catalog,
                capabilities,
                event_capacity,
                capacity,
                thread: Mutex::new(Some(thread)),
                shutdown: Mutex::new(None),
                finished,
                metrics,
                sleep_controller,
                sleep_state,
                sleep_phase,
            }),
            result => {
                let shutdown = match thread.join() {
                    Ok(shutdown) => shutdown,
                    Err(_) => Shutdown {
                        drained: false,
                        error: Some(Error::execution(
                            ExecutionError::Worker,
                            "diffusion worker panicked during startup",
                        )),
                    },
                };
                let message = match result {
                    Ok(Err(error)) => error,
                    Err(_) => shutdown.error.unwrap_or_else(|| {
                        Error::execution(
                            ExecutionError::Worker,
                            "diffusion worker exited before readiness",
                        )
                    }),
                    Ok(Ok(())) => unreachable!(),
                };
                Err(super::StartFailure {
                    message,
                    drained: shutdown.drained,
                })
            }
        }
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn catalog(&self) -> &DiffusionCatalog {
        &self.catalog
    }

    pub fn capabilities(&self) -> &CoreCapabilities {
        &self.capabilities
    }

    pub(super) fn sleep_or_transitioning(&self) -> bool {
        (self.sleep_phase.load(Ordering::Acquire) & SLEEP_PHASE_MASK) != SLEEP_PHASE_AWAKE
    }

    pub fn healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return false;
        }
        check_transfer_health_with_phase(
            self.sleep_phase.as_ref(),
            || super::runtime::check_async_transfers_health(&self.metrics).is_ok(),
            || super::runtime::check_async_transfers_fatal_only(&self.metrics).is_ok(),
        )
    }

    /// Attach a VMM sleep/wake controller owned by the model loader (single-assignment).
    pub fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        let _ = self.sleep_controller.set(controller);
    }

    /// Current VMM sleep state sampled without blocking the diffusion worker loop.
    pub fn sleep_status(&self) -> SleepStatus {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Pre-validate sleep feasibility before pausing HTTP admission.
    pub fn validate_sleep(&self, level: SleepLevel) -> Result<()> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            ));
        }
        let current = self.sleep_status();
        if current.is_sleeping && current.level == Some(2) && level == SleepLevel::Level1 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "server is already sleeping at level 2; wake before sleeping at level 1",
            ));
        }
        controller.validate(level)
    }

    /// Pre-validate wake feasibility before entering the blocking worker admin path.
    pub(super) fn validate_wake(&self) -> Result<()> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            ));
        }
        Ok(())
    }

    fn admin_request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T>>) -> DiffusionAdminCommand,
    ) -> Result<T> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx.send(build(reply_tx)).map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native diffusion worker disconnected",
            )
        })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native diffusion worker exited before completing admin command",
            )
        })?
    }

    /// Drain in-flight diffusion steps and image preparation, then release VMM physical backing.
    pub fn sleep(
        &self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<super::runtime::SleepReport> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        self.admin_request(|reply| DiffusionAdminCommand::Sleep {
            level,
            timeout,
            reply,
        })
    }

    /// Re-create VMM physical backing, restore weights, and resume diffusion execution.
    pub fn wake_up(&self) -> Result<super::runtime::WakeReport> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        self.admin_request(DiffusionAdminCommand::Wake)
    }

    pub(super) fn metrics(&self) -> &super::metrics::Metrics {
        &self.metrics
    }

    pub(super) fn metrics_handle(&self) -> Arc<super::metrics::Metrics> {
        self.metrics.clone()
    }

    pub fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.metrics.persistent_worker_snapshot()
    }

    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        let _ = self.metrics.async_transfers.set(channels);
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn wait(&self, timeout: Duration) -> bool {
        let (lock, signal) = &*self.finished;
        let finished = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *finished {
            return false;
        }
        let (finished, _) = signal
            .wait_timeout(finished, timeout)
            .unwrap_or_else(|e| e.into_inner());
        !*finished
    }

    pub fn generate(&self, requests: Vec<DiffusionRequest>) -> Result<Vec<DiffusionGeneration>> {
        if requests.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion request group must be nonempty",
            ));
        }
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            ));
        }
        if self.sleep_or_transitioning() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        validate_diffusion_requests(&self.catalog, &self.config, &requests)?;

        let mut permits = Vec::with_capacity(requests.len());
        for _ in 0..requests.len() {
            let permit = self.capacity.clone().try_acquire_owned().map_err(|_| {
                Error::admission(
                    AdmissionError::Capacity,
                    "native diffusion request queue is full",
                )
            })?;
            permits.push(Arc::new(permit));
        }

        let (incoming, generations) =
            build_diffusion_generations(requests, permits, self.event_capacity);

        let gate = self.admission_gate.lock().unwrap_or_else(|e| e.into_inner());
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            ));
        }
        if !gate.accepting || self.sleep_or_transitioning() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        match gate.sender.try_send(incoming) {
            Ok(()) => Ok(generations),
            Err(mpsc::TrySendError::Full(_)) => Err(Error::admission(
                AdmissionError::Capacity,
                "native diffusion request queue is full",
            )),
            Err(mpsc::TrySendError::Disconnected(_)) => Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared diffusion runtime is unavailable",
            )),
        }
    }

    pub fn close(&self) -> Shutdown {
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        self.stop.store(true, Ordering::Release);
        let thread = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        let shutdown = match thread {
            Some(thread) => match thread.join() {
                Ok(shutdown) => shutdown,
                Err(_) => Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "diffusion worker panicked during shutdown",
                    )),
                },
            },
            None => Shutdown {
                drained: true,
                error: None,
            },
        };
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}

impl Drop for DiffusionRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        execution::{
            BufferDescriptor, BufferReadback, CompletionRecord, ExecutionTiming, GraphDescriptor,
            InputBinding, OutputReadback, SamplingMode,
        },
        model::{
            ModelConfig, SamplingParameters, SamplingRanges, VisionCapabilities,
            contract::{
                CacheContract, CoreParameter, CoreParameterRange, FrontendContract, GraphContract,
                GraphOperation, IterationBounds, OutputBinding, OutputKind, PreparedContract,
                StateAccess, StateAccessKind, StateView,
            },
        },
        scheduler::SchedulerLimits,
    };
    use std::collections::{BTreeMap, HashMap};

    pub(crate) struct RecordedSubmission {
        pub(crate) kind: GraphKind,
        pub(crate) uploads: HashMap<String, Vec<u8>>,
    }

    pub(crate) struct MockDiffusionExecutor {
        manifest: ExecutionManifest,
        next_fence: u64,
        in_flight: VecDeque<(Fence, usize, Vec<(usize, u64)>)>,
        pub(crate) recorded: Arc<Mutex<Vec<RecordedSubmission>>>,
        pub(crate) rgb_generator: Arc<dyn Fn(u32, u32, u64) -> Vec<u8> + Send + Sync>,
        pub(crate) fail_on_kind: Option<GraphKind>,
        pub(crate) hold_gates: HashMap<GraphKind, Arc<AtomicBool>>,
        pub(crate) panic_on_submit: bool,
        pub(crate) closed: Arc<AtomicBool>,
        pub(crate) multi_host: bool,
        pub(crate) async_transfers: bool,
        pub(crate) sync_idle_calls: Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) validate_peers_calls: Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) peer_sleep_calls: Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) peer_downgrade_calls: Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) peer_wake_calls: Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) peer_sleep_outcome: Option<SleepOutcome>,
        pub(crate) peer_sleep_result: Option<Result<Option<SleepOutcome>>>,
        pub(crate) peer_downgrade_result: Option<Result<Option<SleepOutcome>>>,
        pub(crate) peer_wake_outcome: Option<WakeOutcome>,
        pub(crate) peer_wake_result: Option<Result<Option<WakeOutcome>>>,
        slot_seeds: HashMap<usize, u64>,
    }

    impl MockDiffusionExecutor {
        pub(crate) fn new(
            manifest: ExecutionManifest,
            rgb_generator: Arc<dyn Fn(u32, u32, u64) -> Vec<u8> + Send + Sync>,
        ) -> Self {
            Self {
                manifest,
                next_fence: 1,
                in_flight: VecDeque::new(),
                recorded: Arc::new(Mutex::new(Vec::new())),
                rgb_generator,
                fail_on_kind: None,
                hold_gates: HashMap::new(),
                panic_on_submit: false,
                closed: Arc::new(AtomicBool::new(false)),
                multi_host: false,
                async_transfers: false,
                sync_idle_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                validate_peers_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                peer_sleep_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                peer_downgrade_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                peer_wake_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                peer_sleep_outcome: None,
                peer_sleep_result: None,
                peer_downgrade_result: None,
                peer_wake_outcome: None,
                peer_wake_result: None,
                slot_seeds: HashMap::new(),
            }
        }
    }

    impl DiffusionExecutor for MockDiffusionExecutor {
        fn can_submit_step(
            &self,
            _graph: usize,
            requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> bool {
            if requires_empty_queue {
                self.in_flight.is_empty()
            } else {
                self.in_flight.len() < 2
            }
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }

        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if self.panic_on_submit {
                panic!("simulated executor panic");
            }
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
            self.next_fence += 1;

            let mut upload_map: HashMap<String, Vec<u8>> = HashMap::new();
            for u in uploads {
                let buf = self.manifest.buffer(u.buffer)?;
                let entry = upload_map
                    .entry(u.buffer.to_owned())
                    .or_insert_with(|| vec![0u8; buf.nbytes]);
                entry[u.offset..u.offset + u.bytes.len()].copy_from_slice(u.bytes);
            }

            let kind = self.manifest.graphs[graph].kind;
            let mut lanes = Vec::new();
            if kind == GraphKind::Vision {
                let slot = i64::from_le_bytes(
                    upload_map["vision_slot"][0..8].try_into().unwrap(),
                ) as usize;
                let generation = i64::from_le_bytes(
                    upload_map["vision_generation"][0..8].try_into().unwrap(),
                ) as u64;
                lanes.push((slot, generation));
            } else {
                let live_rows = upload_map
                    .get("live_rows")
                    .map(|b| i32::from_le_bytes(b[0..4].try_into().unwrap()) as usize)
                    .unwrap_or(1);
                let slots_bytes = upload_map.get("row_slot_ids").unwrap();
                let gens_bytes = upload_map.get("row_generations").unwrap();
                let seeds_bytes = upload_map.get("sampling_seed");
                for r in 0..live_rows {
                    let slot = i32::from_le_bytes(
                        slots_bytes[r * 4..r * 4 + 4].try_into().unwrap(),
                    ) as usize;
                    let generation = i64::from_le_bytes(
                        gens_bytes[r * 8..r * 8 + 8].try_into().unwrap(),
                    ) as u64;
                    if let Some(sb) = seeds_bytes {
                        let seed =
                            i64::from_le_bytes(sb[r * 8..r * 8 + 8].try_into().unwrap()) as u64;
                        self.slot_seeds.insert(slot, seed);
                    }
                    lanes.push((slot, generation));
                }
            }

            self.recorded.lock().unwrap().push(RecordedSubmission {
                kind,
                uploads: upload_map,
            });
            self.in_flight.push_back((fence, graph, lanes));
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            if let Some((_, graph_index, _)) = self.in_flight.front() {
                let kind = self.manifest.graphs[*graph_index].kind;
                if self
                    .hold_gates
                    .get(&kind)
                    .is_some_and(|gate| !gate.load(Ordering::Acquire))
                {
                    return Ok(None);
                }
            }
            let Some((fence, graph_index, lanes)) = self.in_flight.pop_front() else {
                return Ok(None);
            };
            let graph = &self.manifest.graphs[graph_index];
            let state_rows = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); state_rows];
            let failed = self.fail_on_kind == Some(graph.kind);
            for &(slot, generation) in &lanes {
                records[slot] = CompletionRecord {
                    status: if failed { 3 } else { 1 },
                    generation: generation as i64,
                    submission_sequence: fence.0 as i64,
                    ..Default::default()
                };
            }
            let mut outputs = Vec::new();
            let mut video_outputs = Vec::new();
            if !graph.output_bindings.is_empty() && !failed {
                let slot = lanes[0].0;
                let seed = self.slot_seeds.get(&slot).copied().unwrap_or(0);
                for binding in &graph.output_bindings {
                    if let Some(video) = self
                        .manifest
                        .video_outputs
                        .iter()
                        .find(|v| v.graph_index == graph_index && v.buffer_name == binding.buffer_name)
                    {
                        let sps = vec![0x67, 0x64, 0x00, 0x28, 0xAC, 0xD9, 0x40];
                        let pps = vec![0x68, 0xEE, 0x3C, 0x80];
                        let frames = (0..video.frames)
                            .map(|idx| {
                                let keyframe = idx == 0;
                                let nal_hdr = if keyframe { 0x65u8 } else { 0x41u8 };
                                let payload = vec![
                                    0,
                                    0,
                                    0,
                                    4,
                                    nal_hdr,
                                    (seed & 0xff) as u8,
                                    (idx & 0xff) as u8,
                                    0x80,
                                ];
                                tinymp4::EncodedVideoFrame {
                                    data: payload,
                                    keyframe,
                                }
                            })
                            .collect();
                        video_outputs.push(crate::execution::EncodedVideoOutput {
                            buffer_name: binding.buffer_name.clone(),
                            result: Ok(tinymp4::EncodedH264Clip {
                                width: video.width,
                                height: video.height,
                                fps: video.fps,
                                sps,
                                pps,
                                frames,
                            }),
                        });
                    } else {
                        let buf = self.manifest.buffer(&binding.buffer_name).unwrap();
                        let bytes = if buf.dtype == Dtype::Float32 {
                            let samples = buf.nbytes / 4;
                            let mut out = Vec::with_capacity(buf.nbytes);
                            for i in 0..samples {
                                let s = ((i as f32 * 0.05).sin() * 0.25) as f32;
                                out.extend_from_slice(&s.to_le_bytes());
                            }
                            out
                        } else {
                            let height = buf.shape[1] as u32;
                            let width = buf.shape[2] as u32;
                            (self.rgb_generator)(width, height, seed)
                        };
                        outputs.push(BufferReadback {
                            buffer_name: binding.buffer_name.clone(),
                            dtype: buf.dtype,
                            shape: buf.shape.clone(),
                            bytes,
                        });
                    }
                }
            }
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(1_000_000);
            Ok(Some(FrameCompletion {
                fence,
                graph_index,
                timing: ExecutionTiming {
                    gpu_ns,
                    wall_ns: 1_000_000,
                    queued: false,
                    readiness: None,
                    grammar_wait_ns: None,
                },
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs,
                video_outputs,
            }))
        }

        fn park(&self) -> bool {
            false
        }

        fn outstanding(&self) -> usize {
            self.in_flight.len()
        }

        fn is_multi_host(&self) -> bool {
            self.multi_host
        }

        fn has_async_transfers(&self) -> bool {
            self.async_transfers
        }

        fn synchronize_idle(&self) -> Result<()> {
            self.sync_idle_calls.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }

        fn validate_peers_sleep(&mut self, _level: SleepLevel) -> Result<()> {
            self.validate_peers_calls.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }

        fn sleep_peers(
            &mut self,
            _level: SleepLevel,
            _timeout: Duration,
        ) -> Result<Option<SleepOutcome>> {
            self.peer_sleep_calls.fetch_add(1, Ordering::AcqRel);
            if let Some(result) = self.peer_sleep_result.clone() {
                result
            } else {
                Ok(self.peer_sleep_outcome)
            }
        }

        fn downgrade_peers(&mut self, _timeout: Duration) -> Result<Option<SleepOutcome>> {
            self.peer_downgrade_calls.fetch_add(1, Ordering::AcqRel);
            if let Some(result) = self.peer_downgrade_result.clone() {
                result
            } else {
                Ok(self.peer_sleep_outcome)
            }
        }

        fn wake_peers(
            &mut self,
            _current_level: SleepLevel,
            _timeout: Duration,
        ) -> Result<Option<WakeOutcome>> {
            self.peer_wake_calls.fetch_add(1, Ordering::AcqRel);
            if let Some(result) = self.peer_wake_result.clone() {
                result
            } else {
                Ok(self.peer_wake_outcome)
            }
        }

        fn close(&mut self) -> Shutdown {
            self.closed.store(true, Ordering::Release);
            self.in_flight.clear();
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    pub(crate) fn test_diffusion_manifest_and_config(
        core_params: Vec<CoreParameter>,
    ) -> (ExecutionManifest, ModelConfig) {
        let max_active = 2usize;
        let slots = max_active.next_power_of_two();
        let prompt_cap = 64usize;

        let mut addr = 0x10_0000usize;
        let mut make_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> BufferDescriptor {
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            addr = (addr + 255) & !255;
            let buf = BufferDescriptor {
                name: name.into(),
                address: addr,
                nbytes,
                dtype,
                shape,
                strides,
            };
            addr += nbytes;
            buf
        };

        let mut buffers = vec![
            make_buf("frame_index", Dtype::Int32, vec![1]),
            make_buf("submission_sequence", Dtype::Int64, vec![1]),
            make_buf("completion_records", Dtype::Int64, vec![2, slots, 24]),
            make_buf("request_state_rows", Dtype::Int32, vec![slots, 1]),
            make_buf("row_slot_ids", Dtype::Int32, vec![slots]),
            make_buf("row_generations", Dtype::Int64, vec![slots]),
            make_buf("live_rows", Dtype::Int32, vec![1]),
            make_buf("token_ids", Dtype::Int32, vec![prompt_cap]),
            make_buf("query_lengths", Dtype::Int32, vec![slots]),
            make_buf("diffusion_step_index", Dtype::Int32, vec![slots]),
            make_buf("diffusion_step_count", Dtype::Int32, vec![slots]),
            make_buf("image_width", Dtype::Int32, vec![slots]),
            make_buf("image_height", Dtype::Int32, vec![slots]),
            make_buf("sampling_seed", Dtype::Int64, vec![slots]),
            make_buf("state_pool", Dtype::Float32, vec![slots, 16]),
            make_buf("rgb_16x16", Dtype::Uint8, vec![1, 16, 16, 3]),
            make_buf("rgb_32x16", Dtype::Uint8, vec![1, 16, 32, 3]),
        ];
        for p in &core_params {
            buffers.push(make_buf(&p.name, Dtype::Float32, vec![slots]));
        }

        let binding = |buffer: &str, source: ValueSource, indexing: InputIndexing, padding: i64| {
            ValueBinding {
                buffer: buffer.into(),
                source,
                indexing,
                value_offset: 0,
                padding,
                tensor: String::new(),
                parameter: String::new(),
            }
        };
        let buf_sizes: HashMap<String, usize> =
            buffers.iter().map(|b| (b.name.clone(), b.nbytes)).collect();
        let mut host_offsets: HashMap<String, usize> = HashMap::new();
        let mut next_host_offset = 0usize;
        for buf in &buffers {
            if matches!(
                buf.name.as_str(),
                "completion_records" | "state_pool" | "rgb_16x16" | "rgb_32x16"
            ) {
                continue;
            }
            next_host_offset = (next_host_offset + 63) & !63;
            host_offsets.insert(buf.name.clone(), next_host_offset);
            next_host_offset += buf.nbytes;
        }
        let input_frame_bytes = ((next_host_offset + 255) & !255).max(256);
        let input_binding = |name: &str| InputBinding {
            buffer_name: name.into(),
            host_offset: host_offsets[name],
            nbytes: buf_sizes[name],
        };

        let encode_inputs = vec![
            binding("request_state_rows", ValueSource::LiveStateRows, InputIndexing::RequestRow, 0),
            binding("row_slot_ids", ValueSource::RequestSlot, InputIndexing::SubmissionRow, -1),
            binding("row_generations", ValueSource::RequestGeneration, InputIndexing::SubmissionRow, 0),
            binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar, 0),
            binding("sampling_seed", ValueSource::SamplingSeed, InputIndexing::SubmissionRow, 0),
            binding("image_width", ValueSource::ImageWidth, InputIndexing::SubmissionRow, 0),
            binding("image_height", ValueSource::ImageHeight, InputIndexing::SubmissionRow, 0),
            binding("diffusion_step_count", ValueSource::DiffusionStepCount, InputIndexing::SubmissionRow, 0),
            binding("token_ids", ValueSource::PromptToken, InputIndexing::PackedToken, 0),
            binding("query_lengths", ValueSource::QueryLength, InputIndexing::SubmissionRow, 0),
        ];

        let mut denoise_inputs = vec![
            binding("request_state_rows", ValueSource::LiveStateRows, InputIndexing::RequestRow, 0),
            binding("row_slot_ids", ValueSource::RequestSlot, InputIndexing::SubmissionRow, -1),
            binding("row_generations", ValueSource::RequestGeneration, InputIndexing::SubmissionRow, 0),
            binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar, 0),
            binding("sampling_seed", ValueSource::SamplingSeed, InputIndexing::SubmissionRow, 0),
            binding("image_width", ValueSource::ImageWidth, InputIndexing::SubmissionRow, 0),
            binding("image_height", ValueSource::ImageHeight, InputIndexing::SubmissionRow, 0),
            binding("diffusion_step_index", ValueSource::DiffusionStepIndex, InputIndexing::SubmissionRow, 0),
            binding("diffusion_step_count", ValueSource::DiffusionStepCount, InputIndexing::SubmissionRow, 0),
        ];
        for p in &core_params {
            denoise_inputs.push(ValueBinding {
                buffer: p.name.clone(),
                source: ValueSource::CoreParameter,
                indexing: InputIndexing::SubmissionRow,
                value_offset: 0,
                padding: 0,
                tensor: String::new(),
                parameter: p.name.clone(),
            });
        }

        let decode_inputs = vec![
            binding("request_state_rows", ValueSource::LiveStateRows, InputIndexing::RequestRow, 0),
            binding("row_slot_ids", ValueSource::RequestSlot, InputIndexing::SubmissionRow, -1),
            binding("row_generations", ValueSource::RequestGeneration, InputIndexing::SubmissionRow, 0),
            binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar, 0),
            binding("image_width", ValueSource::ImageWidth, InputIndexing::SubmissionRow, 0),
            binding("image_height", ValueSource::ImageHeight, InputIndexing::SubmissionRow, 0),
        ];

        let state_access = vec![StateAccess {
            view: StateView {
                buffer: "state_pool".into(),
                offset: 0,
                stride: 16 * 4,
                nbytes: 16 * 4,
            },
            access: StateAccessKind::ReadWrite,
        }];

        let graph_desc = |name: &str,
                          kind: GraphKind,
                          handle: usize,
                          batch_capacity: usize,
                          token_capacity: usize,
                          bindings: &[ValueBinding],
                          out: Option<&str>| GraphDescriptor {
            grammar_delivery: false,
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            handle,
            batch_capacity,
            token_capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 1_000_000,
            input_bindings: [
                input_binding("frame_index"),
                input_binding("submission_sequence"),
            ]
            .into_iter()
            .chain(bindings.iter().map(|b| input_binding(&b.buffer)))
            .collect(),
            tuned_bindings: Vec::new(),
            output_bindings: out
                .into_iter()
                .map(|buffer_name| OutputReadback {
                    buffer_name: buffer_name.into(),
                    rank_zero_only: true,
                })
                .collect(),
            confidence_width: 0,
            draft_tokens: 0,
        };

        let graphs = vec![
            graph_desc("encode_b1", GraphKind::DiffusionEncode, 1, 1, prompt_cap, &encode_inputs, None),
            graph_desc("denoise_b1_16", GraphKind::DiffusionDenoise, 2, 1, 16, &denoise_inputs, None),
            graph_desc("denoise_b2_16", GraphKind::DiffusionDenoise, 3, 2, 16, &denoise_inputs, None),
            graph_desc("denoise_b1_32", GraphKind::DiffusionDenoise, 4, 1, 32, &denoise_inputs, None),
            graph_desc("decode_16x16", GraphKind::DiffusionDecode, 5, 1, 16, &decode_inputs, Some("rgb_16x16")),
            graph_desc("decode_32x16", GraphKind::DiffusionDecode, 6, 1, 32, &decode_inputs, Some("rgb_32x16")),
        ];

        let graph_contracts = vec![
            GraphContract {
                graph: "encode_b1".into(),
                kind: GraphOperation::DiffusionEncode,
                inputs: encode_inputs,
                state: state_access.clone(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: Vec::new(),
            },
            GraphContract {
                graph: "denoise_b1_16".into(),
                kind: GraphOperation::DiffusionDenoise,
                inputs: denoise_inputs.clone(),
                state: state_access.clone(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: Vec::new(),
            },
            GraphContract {
                graph: "denoise_b2_16".into(),
                kind: GraphOperation::DiffusionDenoise,
                inputs: denoise_inputs.clone(),
                state: state_access.clone(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: Vec::new(),
            },
            GraphContract {
                graph: "denoise_b1_32".into(),
                kind: GraphOperation::DiffusionDenoise,
                inputs: denoise_inputs,
                state: state_access.clone(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: Vec::new(),
            },
            GraphContract {
                graph: "decode_16x16".into(),
                kind: GraphOperation::DiffusionDecode,
                inputs: decode_inputs.clone(),
                state: state_access.clone(),
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: vec![OutputBinding {
                    buffer: "rgb_16x16".into(),
                    kind: OutputKind::ImageRgbU8,
                    rate_hz: 0,
                    default_variant: true,
                }],
            },
            GraphContract {
                graph: "decode_32x16".into(),
                kind: GraphOperation::DiffusionDecode,
                inputs: decode_inputs,
                state: state_access,
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
                outputs: vec![OutputBinding {
                    buffer: "rgb_32x16".into(),
                    kind: OutputKind::ImageRgbU8,
                    rate_hz: 0,
                    default_variant: false,
                }],
            },
        ];

        let manifest = ExecutionManifest {
            grammar_delivery: None,
            abi_version: crate::execution::ABI_VERSION,
            device: 0,
            context: 1,
            max_active,
            completion_token_capacity: 8,
            input_frame_bytes,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers,
            graphs,
            tuning_graphs: Vec::new(),
            persistent_workers: Vec::new(),
            cache: None,
            engram: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            collectives: None,
            async_transfers: None,
            peer_copy_graphs: Vec::new(), video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
        };

        let iteration_bounds = IterationBounds {
            default_steps: 4,
            min_steps: 1,
            max_steps: 16,
        };

        let config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: prompt_cap,
            contract: PreparedContract {
                version: 3,
                vocabulary: 0,
                input_vocabulary: 256,
                vision: VisionCapabilities::disabled(),
                cache: CacheContract {
                    codec_layout: None,
                    page_tokens: 0,
                    regions: Vec::new(),
                    page_tables: Vec::new(),
                },
                graphs: graph_contracts,
                frontend: FrontendContract {
                    tools: None,
                    reasoning: None,
                    image_preparation: None,
                    image_layout: None,
                    rejected_tokens: Vec::new(),
                    position_dimensions: 0,
                    assistant_marker: String::new(),
                    message_end_markers: Vec::new(),
                    prefix_boundary: None,
                    image_tokens: None,
                speech: None,
                },
                core_parameters: core_params,
                iteration_bounds: Some(iteration_bounds),
            audio_input: Default::default(),
            },
            identity: [0x42; 32],
            model_id: "org/test-diffusion".into(),
            limits: SchedulerLimits {
                request_slots: slots,
                max_active,
                max_sequence_tokens: prompt_cap,
                prefill_chunk_size: 0,
                pages: 0,
                snapshots: 0,
            },
            eos_token_ids: Vec::new(),
            sampling_defaults: SamplingParameters::default(),
            sampling_ranges: SamplingRanges::default(),
            max_new_tokens: 0,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 0,
            decode_weight_bytes: 0,
            device_pages: None,
        };

        (manifest, config)
    }

    #[test]
    fn diffusion_inputs_packs_all_stage_bindings_and_core_parameters() {
        let params = vec![CoreParameter {
            name: "guidance_scale".into(),
            default_value: 4.0,
            range: Some(CoreParameterRange { min: 1.0, max: 20.0 }),
        }];
        let (manifest, config) = test_diffusion_manifest_and_config(params);
        let catalog = DiffusionCatalog::from_contract(&manifest, &config.contract).unwrap();
        let mut packer = DiffusionInputs::new(&config, &manifest).unwrap();

        let mut core_parameters = BTreeMap::new();
        core_parameters.insert("guidance_scale".into(), 7.5f32);
        let req = DiffusionRequest {
            prompt_tokens: vec![10, 20, 30],
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: 1,
            total_steps: 4,
            seed: 987_654_321,
            core_parameters,
        };

        // Pack Encode
        let encode_step = DiffusionStep {
            graph_index: 0,
            kind: GraphKind::DiffusionEncode,
            lanes: vec![crate::scheduler::DiffusionLane {
                handle: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                slot: 0,
                generation: 1,
                state_row: 1,
                step_index: 0,
                total_steps: 4,
                resolution_index: 1,
            }],
            requires_empty_queue: true,
            blocks_following: true,
            resolution_index: None,
        };
        let active: Vec<Option<&DiffusionRequest>> = vec![Some(&req), None];
        let image_slots = vec![None, None];
        packer
            .pack(&encode_step, &active, &image_slots, &catalog)
            .unwrap();
        let uploads: HashMap<_, _> = packer
            .uploads()
            .into_iter()
            .map(|u| (u.buffer.to_owned(), u.bytes.to_vec()))
            .collect();
        assert_eq!(
            i32::from_le_bytes(uploads["request_state_rows"][0..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            i32::from_le_bytes(uploads["live_rows"][0..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            i32::from_le_bytes(uploads["row_slot_ids"][0..4].try_into().unwrap()),
            0
        );
        assert_eq!(
            i32::from_le_bytes(uploads["row_slot_ids"][4..8].try_into().unwrap()),
            -1
        );
        assert_eq!(
            i32::from_le_bytes(uploads["query_lengths"][0..4].try_into().unwrap()),
            3
        );
        assert_eq!(
            i64::from_le_bytes(uploads["sampling_seed"][0..8].try_into().unwrap()),
            987_654_321
        );
        assert_eq!(
            i32::from_le_bytes(uploads["image_width"][0..4].try_into().unwrap()),
            32
        );
        assert_eq!(
            i32::from_le_bytes(uploads["image_height"][0..4].try_into().unwrap()),
            16
        );
        assert_eq!(
            uploads["token_ids"],
            [10i32, 20, 30]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
        );

        // Pack Denoise
        let denoise_step = DiffusionStep {
            graph_index: 3,
            kind: GraphKind::DiffusionDenoise,
            lanes: vec![crate::scheduler::DiffusionLane {
                handle: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                slot: 0,
                generation: 1,
                state_row: 1,
                step_index: 2,
                total_steps: 4,
                resolution_index: 1,
            }],
            requires_empty_queue: false,
            blocks_following: false,
            resolution_index: None,
        };
        let mut null_row_step = denoise_step.clone();
        null_row_step.lanes[0].state_row = 0;
        assert!(
            packer
                .pack(&null_row_step, &active, &image_slots, &catalog)
                .is_err()
        );

        packer
            .pack(&denoise_step, &active, &image_slots, &catalog)
            .unwrap();
        let uploads: HashMap<_, _> = packer
            .uploads()
            .into_iter()
            .map(|u| (u.buffer.to_owned(), u.bytes.to_vec()))
            .collect();
        assert_eq!(
            i32::from_le_bytes(uploads["request_state_rows"][0..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            i32::from_le_bytes(uploads["diffusion_step_index"][0..4].try_into().unwrap()),
            2
        );
        assert_eq!(
            i32::from_le_bytes(uploads["diffusion_step_count"][0..4].try_into().unwrap()),
            4
        );
        assert_eq!(
            f32::from_le_bytes(uploads["guidance_scale"][0..4].try_into().unwrap()),
            7.5
        );
    }

    #[tokio::test]
    async fn diffusion_worker_panic_notifies_consumers_and_drains_executor() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let closed = Arc::new(AtomicBool::new(false));
        let closed_for_exec = closed.clone();
        let exec_manifest = manifest.clone();
        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            4,
            16,
            DiffusionPolicyConfig::default(),
            move || {
                let mut exec = MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                );
                exec.panic_on_submit = true;
                exec.closed = closed_for_exec;
                Ok(exec)
            },
        )
        .unwrap();

        let mut gens = runtime
            .generate(vec![DiffusionRequest {
                prompt_tokens: vec![1, 2],
                prompt_positions: Vec::new(),
                vision_token_indices: Vec::new(),
                vision_images: Vec::new(),
                resolution_index: 0,
                total_steps: 2,
                seed: 7,
                core_parameters: BTreeMap::new(),
            }])
            .unwrap();
        let event = gens[0].events.recv().await.unwrap();
        assert!(matches!(event, DiffusionEvent::Error(_)));
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_some());
        assert!(closed.load(Ordering::Acquire));
    }

    #[test]
    fn diffusion_inputs_packs_vision_positions_indices_slot_and_clears_stale_tail() {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(Vec::new());
        let prompt_cap = manifest.graphs[0].token_capacity;
        config.contract.vision = VisionCapabilities {
            feature_slots: 2,
            features_per_request: 16,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![64],
            patch_features: 0,
        };
        config.contract.frontend.image_preparation =
            Some(crate::model::contract::ImagePreparationKind::Qwen);
        config.contract.frontend.image_layout =
            Some(crate::model::contract::ImageLayoutKind::Qwen);
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.image_tokens =
            Some(crate::model::contract::ImageTokenLayout {
                feature_token: 1,
                span: None,
            });

        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> InputBinding {
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            manifest.buffers.push(BufferDescriptor {
                name: name.into(),
                address: next_addr,
                nbytes,
                dtype,
                shape,
                strides,
            });
            next_addr = (next_addr + nbytes).next_multiple_of(8);
            let ib = InputBinding {
                buffer_name: name.into(),
                host_offset: next_host,
                nbytes,
            };
            next_host = (next_host + nbytes).next_multiple_of(8);
            ib
        };

        for (name, source, indexing, dtype, shape, padding) in [
            (
                "prefill_positions",
                ValueSource::PromptPosition,
                InputIndexing::PackedToken,
                Dtype::Int64,
                vec![prompt_cap, 3],
                0,
            ),
            (
                "vision_token_indices",
                ValueSource::ImageFeatureIndex,
                InputIndexing::PackedToken,
                Dtype::Int32,
                vec![prompt_cap],
                -1,
            ),
            (
                "vision_feature_slot",
                ValueSource::ImageFeatureSlot,
                InputIndexing::Scalar,
                Dtype::Int32,
                vec![1],
                -1,
            ),
        ] {
            manifest.graphs[0]
                .input_bindings
                .push(add_buf(name, dtype, shape));
            config.contract.graphs[0].inputs.push(ValueBinding {
                buffer: name.into(),
                source,
                indexing,
                value_offset: 0,
                padding,
                tensor: String::new(),
                parameter: String::new(),
            });
        }
        let frame_ib = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_ib = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();
        manifest.graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "vision_64".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            output_bindings: Vec::new(),
            input_bindings: vec![frame_ib, seq_ib],
            tuned_bindings: Vec::new(),
        });
        config.contract.graphs.push(GraphContract {
            graph: "vision_64".into(),
            kind: GraphOperation::Vision,
            inputs: Vec::new(),
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: Vec::new(),
        });
        manifest.input_frame_bytes = next_host;

        let catalog = DiffusionCatalog::from_contract(&manifest, &config.contract).unwrap();
        let mut packer = DiffusionInputs::new(&config, &manifest).unwrap();

        let encode_step = DiffusionStep {
            graph_index: 0,
            kind: GraphKind::DiffusionEncode,
            lanes: vec![crate::scheduler::DiffusionLane {
                handle: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                slot: 0,
                generation: 1,
                state_row: 1,
                step_index: 0,
                total_steps: 4,
                resolution_index: 0,
            }],
            requires_empty_queue: true,
            blocks_following: true,
            resolution_index: None,
        };

        // 1. Pack a vision-conditioned edit request with explicit 3D positions and feature indices.
        let edit_req = DiffusionRequest {
            prompt_tokens: vec![10, 20, 30, 40],
            prompt_positions: vec![[0, 0, 0], [1, 0, 0], [1, 0, 1], [2, 2, 2]],
            vision_token_indices: vec![-1, 0, 1, -1],
            vision_images: Vec::new(),
            resolution_index: 0,
            total_steps: 4,
            seed: 42,
            core_parameters: BTreeMap::new(),
        };
        let active_edit: Vec<Option<&DiffusionRequest>> = vec![Some(&edit_req), None];
        let image_slots = vec![Some(1), None];
        packer
            .pack(&encode_step, &active_edit, &image_slots, &catalog)
            .unwrap();
        let uploads: HashMap<_, _> = packer
            .uploads()
            .into_iter()
            .map(|u| (u.buffer.to_owned(), u.bytes.to_vec()))
            .collect();
        assert_eq!(
            i32::from_le_bytes(uploads["vision_feature_slot"][0..4].try_into().unwrap()),
            1
        );
        let decode_i64 = |buf: &[u8]| -> Vec<i64> {
            buf.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let decode_i32 = |buf: &[u8]| -> Vec<i32> {
            buf.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let pos = decode_i64(&uploads["prefill_positions"]);
        assert_eq!(pos.len(), prompt_cap * 3);
        assert_eq!(&pos[0..12], &[0, 0, 0, 1, 0, 0, 1, 0, 1, 2, 2, 2]);
        assert!(pos[12..].iter().all(|&v| v == 0));

        let vis_idx = decode_i32(&uploads["vision_token_indices"]);
        assert_eq!(vis_idx.len(), prompt_cap);
        assert_eq!(&vis_idx[0..4], &[-1, 0, 1, -1]);
        assert!(vis_idx[4..].iter().all(|&v| v == -1));

        // 2. Pack a shorter T2I request with empty positions/indices and no slot.
        // Verify 1D fallback positions, -1 slot, and full-bucket clearing of stale tail values.
        let t2i_req = DiffusionRequest {
            prompt_tokens: vec![7, 8],
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: 0,
            total_steps: 4,
            seed: 43,
            core_parameters: BTreeMap::new(),
        };
        let active_t2i: Vec<Option<&DiffusionRequest>> = vec![Some(&t2i_req), None];
        let no_slots = vec![None, None];
        packer
            .pack(&encode_step, &active_t2i, &no_slots, &catalog)
            .unwrap();
        let uploads: HashMap<_, _> = packer
            .uploads()
            .into_iter()
            .map(|u| (u.buffer.to_owned(), u.bytes.to_vec()))
            .collect();
        assert_eq!(
            i32::from_le_bytes(uploads["vision_feature_slot"][0..4].try_into().unwrap()),
            -1
        );
        let pos = decode_i64(&uploads["prefill_positions"]);
        assert_eq!(pos.len(), prompt_cap * 3);
        assert_eq!(&pos[0..6], &[0, 0, 0, 1, 1, 1]);
        assert!(pos[6..].iter().all(|&v| v == 0));
        assert!(decode_i32(&uploads["vision_token_indices"]).iter().all(|&v| v == -1));
    }

    pub(crate) fn test_diffusion_vision_manifest_and_config(
        feature_slots: usize,
        core_params: Vec<CoreParameter>,
        image_pad_id: u32,
        input_vocabulary: usize,
    ) -> (ExecutionManifest, ModelConfig) {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(core_params);
        let prompt_cap = manifest.graphs[0].token_capacity;
        config.contract.vocabulary = 0;
        config.contract.input_vocabulary = input_vocabulary;
        config.contract.vision = VisionCapabilities {
            feature_slots,
            features_per_request: 32,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![64],
            patch_features: 0,
        };
        config.contract.frontend.image_preparation =
            Some(crate::model::contract::ImagePreparationKind::Qwen);
        config.contract.frontend.image_layout =
            Some(crate::model::contract::ImageLayoutKind::Qwen);
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.image_tokens =
            Some(crate::model::contract::ImageTokenLayout {
                feature_token: image_pad_id,
                span: None,
            });

        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> InputBinding {
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            manifest.buffers.push(BufferDescriptor {
                name: name.into(),
                address: next_addr,
                nbytes,
                dtype,
                shape,
                strides,
            });
            next_addr = (next_addr + nbytes).next_multiple_of(8);
            let ib = InputBinding {
                buffer_name: name.into(),
                host_offset: next_host,
                nbytes,
            };
            next_host = (next_host + nbytes).next_multiple_of(8);
            ib
        };

        for (name, source, indexing, dtype, shape, padding) in [
            (
                "prefill_positions",
                ValueSource::PromptPosition,
                InputIndexing::PackedToken,
                Dtype::Int64,
                vec![prompt_cap, 3],
                0,
            ),
            (
                "vision_token_indices",
                ValueSource::ImageFeatureIndex,
                InputIndexing::PackedToken,
                Dtype::Int32,
                vec![prompt_cap],
                -1,
            ),
            (
                "vision_feature_slot",
                ValueSource::ImageFeatureSlot,
                InputIndexing::Scalar,
                Dtype::Int32,
                vec![1],
                -1,
            ),
        ] {
            manifest.graphs[0]
                .input_bindings
                .push(add_buf(name, dtype, shape));
            config.contract.graphs[0].inputs.push(ValueBinding {
                buffer: name.into(),
                source,
                indexing,
                value_offset: 0,
                padding,
                tensor: String::new(),
                parameter: String::new(),
            });
        }

        let frame_ib = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_ib = manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();
        let mut vision_ibs = vec![frame_ib, seq_ib];
        let mut vision_inputs = Vec::new();
        for (buf, source, dtype, shape, tensor) in [
            ("vision_slot", ValueSource::RequestSlot, Dtype::Int64, vec![1], ""),
            ("vision_generation", ValueSource::RequestGeneration, Dtype::Int64, vec![1], ""),
            ("vision_enc_feature_slot", ValueSource::ImageFeatureSlot, Dtype::Int32, vec![1], ""),
            ("vision_pixel_values", ValueSource::ImageTensor, Dtype::Float32, vec![64, 1536], "vision_pixel_values"),
            ("vision_position_ids", ValueSource::ImageTensor, Dtype::Int64, vec![64, 2], "vision_position_ids"),
            ("vision_interpolation_indices", ValueSource::ImageTensor, Dtype::Int64, vec![64, 4], "vision_interpolation_indices"),
            ("vision_interpolation_weights", ValueSource::ImageTensor, Dtype::Float32, vec![64, 4], "vision_interpolation_weights"),
            ("vision_cu_seqlens", ValueSource::ImageTensor, Dtype::Int32, vec![2], "vision_cu_seqlens"),
            ("vision_num_patches", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_num_patches"),
            ("vision_feature_offset", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_feature_offset"),
        ] {
            vision_ibs.push(add_buf(buf, dtype, shape));
            vision_inputs.push(ValueBinding {
                buffer: buf.into(),
                source,
                indexing: InputIndexing::Scalar,
                value_offset: 0,
                padding: 0,
                tensor: tensor.into(),
                parameter: String::new(),
            });
        }
        manifest.graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "vision_64".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000_000,
            output_bindings: Vec::new(),
            input_bindings: vision_ibs,
            tuned_bindings: Vec::new(),
        });
        config.contract.graphs.push(GraphContract {
            graph: "vision_64".into(),
            kind: GraphOperation::Vision,
            inputs: vision_inputs,
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: Vec::new(),
        });
        manifest.input_frame_bytes = next_host;
        (manifest, config)
    }

    fn make_prepared_qwen_image(
        processor: &Arc<crate::frontend::images::ImageProcessor>,
        width: usize,
        height: usize,
        seed: u8,
        token_span: std::ops::Range<usize>,
        feature_start: usize,
    ) -> PreparedImageInput {
        let mut pixels = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 7) as u8).wrapping_add(seed));
                pixels.push(((y * 11) as u8).wrapping_add(seed.wrapping_mul(3)));
                pixels.push((((x + y) * 5) as u8).wrapping_add(seed.wrapping_mul(5)));
            }
        }
        let rgb = crate::frontend::images::RgbImage::new(width, height, pixels).unwrap();
        let description = processor.describe_image(&rgb).unwrap();
        let tokens = description.geometry.tokens;
        let input = crate::frontend::images::ImageInput {
            description,
            source: crate::frontend::images::ImageSource::Decoded(Arc::new(rgb)),
        };
        PreparedImageInput::new(
            input,
            token_span,
            feature_start..feature_start + tokens,
            processor.clone(),
        )
    }

    fn test_qwen_processor(config: &ModelConfig) -> Arc<crate::frontend::images::ImageProcessor> {
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        Arc::new(
            ImageProcessor::load(
                ImageSettings::Qwen(QwenImageSettings {
                    min_pixels: 1024,
                    max_pixels: 1024,
                    position_side: 48,
                    image_token_id: 200,
                    video_token_id: 201,
                }),
                ImageLimits::for_vision(&config.contract.vision, config.limits.max_sequence_tokens)
                    .unwrap(),
            )
            .unwrap(),
        )
    }

    #[test]
    fn catalog_validate_accepts_diffusion_only_with_vision_and_rejects_mismatches() {
        let (manifest, config) = test_diffusion_vision_manifest_and_config(1, Vec::new(), 200, 256);
        assert_eq!(config.contract.vocabulary, 0);
        assert_eq!(config.contract.cache.page_tokens, 0);
        assert!(config.contract.vision.enabled());
        assert!(config.contract.is_diffusion_only());
        crate::model::catalog::validate(&config, &manifest).unwrap();

        // Missing vision graph for a declared patch capacity fails validation.
        let mut missing_cap = config.clone();
        missing_cap.contract.vision.patch_capacities.push(128);
        assert!(crate::model::catalog::validate(&missing_cap, &manifest).is_err());

        // Vision graph present when vision is disabled fails validation.
        let (mut no_vis_manifest, no_vis_config) = test_diffusion_manifest_and_config(Vec::new());
        let frame_ib = no_vis_manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "frame_index")
            .unwrap()
            .clone();
        let seq_ib = no_vis_manifest.graphs[0]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "submission_sequence")
            .unwrap()
            .clone();
        no_vis_manifest.graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "stray_vision".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: no_vis_manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            output_bindings: Vec::new(),
            input_bindings: vec![frame_ib, seq_ib],
            tuned_bindings: Vec::new(),
        });
        let mut stray_config = no_vis_config.clone();
        stray_config.contract.graphs.push(GraphContract {
            graph: "stray_vision".into(),
            kind: GraphOperation::Vision,
            inputs: Vec::new(),
            state: Vec::new(),
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: Vec::new(),
            pending_token: None,
            tuned_bindings: Vec::new(),
            outputs: Vec::new(),
        });
        assert!(crate::model::catalog::validate(&stray_config, &no_vis_manifest).is_err());
    }

    #[tokio::test]
    async fn diffusion_runtime_executes_multi_image_vision_encode_denoise_decode_and_t2i() {
        let (manifest, config) = test_diffusion_vision_manifest_and_config(1, Vec::new(), 200, 256);
        let processor = test_qwen_processor(&config);
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();
        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                let mut exec = MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                );
                exec.recorded = recorded_exec;
                Ok(exec)
            },
        )
        .unwrap();

        // Build a 2-image request: [text_tok, img0_tokens..., text_tok, img1_tokens..., text_tok].
        let img0 = make_prepared_qwen_image(&processor, 32, 32, 11, 1..2, 0);
        let img0_tokens = img0.geometry.tokens;
        let img1 = make_prepared_qwen_image(
            &processor,
            32,
            32,
            29,
            1 + img0_tokens + 1..1 + img0_tokens + 2,
            img0_tokens,
        );
        let img1_tokens = img1.geometry.tokens;
        let mut prompt_tokens = vec![10u32];
        let mut prompt_positions = vec![[0i64, 0, 0]];
        let mut vision_token_indices = vec![-1i32];
        for i in 0..img0_tokens {
            prompt_tokens.push(200);
            prompt_positions.push([1, 0, i as i64]);
            vision_token_indices.push(i as i32);
        }
        prompt_tokens.push(11);
        prompt_positions.push([2, 2, 2]);
        vision_token_indices.push(-1);
        for i in 0..img1_tokens {
            prompt_tokens.push(200);
            prompt_positions.push([3, 0, i as i64]);
            vision_token_indices.push((img0_tokens + i) as i32);
        }
        prompt_tokens.push(12);
        prompt_positions.push([4, 4, 4]);
        vision_token_indices.push(-1);

        let mut gens = runtime
            .generate(vec![DiffusionRequest {
                prompt_tokens: prompt_tokens.clone(),
                prompt_positions: prompt_positions.clone(),
                vision_token_indices: vision_token_indices.clone(),
                vision_images: vec![img0, img1],
                resolution_index: 0,
                total_steps: 2,
                seed: 51,
                core_parameters: BTreeMap::new(),
            }])
            .unwrap();

        let mut progress_steps = Vec::new();
        let mut decoded = None;
        while let Some(ev) = gens[0].events.recv().await {
            match ev {
                DiffusionEvent::Progress { step, total_steps } => {
                    assert_eq!(total_steps, 2);
                    progress_steps.push(step);
                }
                DiffusionEvent::Completed(img) => {
                    decoded = Some(img);
                    break;
                }
                DiffusionEvent::CompletedVideo(_) => panic!("unexpected video completion"),
                DiffusionEvent::Error(err) => panic!("unexpected diffusion error: {err}"),
            }
        }
        assert_eq!(progress_steps, vec![1, 2]);
        let img = decoded.expect("expected decoded image");
        assert_eq!((img.width, img.height), (16, 16));
        assert_eq!(img.bytes, vec![51u8; 16 * 16 * 3]);

        // Verify exact upload order and payload for both Vision steps and DiffusionEncode.
        {
            let steps = recorded.lock().unwrap();
            let kinds: Vec<GraphKind> = steps.iter().map(|s| s.kind).collect();
            assert_eq!(
                kinds,
                vec![
                    GraphKind::Vision,
                    GraphKind::Vision,
                    GraphKind::DiffusionEncode,
                    GraphKind::DiffusionDenoise,
                    GraphKind::DiffusionDenoise,
                    GraphKind::DiffusionDecode,
                ]
            );
            for (idx, expected_offset) in [(0usize, 0i32), (1usize, img0_tokens as i32)] {
                let u = &steps[idx].uploads;
                assert_eq!(i64::from_le_bytes(u["vision_slot"][0..8].try_into().unwrap()), 0);
                assert_eq!(
                    i64::from_le_bytes(u["vision_generation"][0..8].try_into().unwrap()),
                    1
                );
                assert_eq!(
                    i32::from_le_bytes(u["vision_enc_feature_slot"][0..4].try_into().unwrap()),
                    0
                );
                assert_eq!(
                    i32::from_le_bytes(u["vision_feature_offset"][0..4].try_into().unwrap()),
                    expected_offset
                );
                let num_patches =
                    i32::from_le_bytes(u["vision_num_patches"][0..4].try_into().unwrap());
                assert!(num_patches > 0);
                assert!(
                    u["vision_pixel_values"].iter().any(|&b| b != 0),
                    "vision_pixel_values must contain materialized pixel data"
                );
            }
            let enc = &steps[2].uploads;
            assert_eq!(
                i32::from_le_bytes(enc["vision_feature_slot"][0..4].try_into().unwrap()),
                0
            );
            let uploaded_vis_idx: Vec<i32> = enc["vision_token_indices"]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(&uploaded_vis_idx[..vision_token_indices.len()], vision_token_indices.as_slice());
            assert!(uploaded_vis_idx[vision_token_indices.len()..].iter().all(|&v| v == -1));
            let uploaded_pos: Vec<i64> = enc["prefill_positions"]
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let flat_expected: Vec<i64> = prompt_positions.iter().flatten().copied().collect();
            assert_eq!(&uploaded_pos[..flat_expected.len()], flat_expected.as_slice());
            assert!(uploaded_pos[flat_expected.len()..].iter().all(|&v| v == 0));
        }

        // Run a plain T2I request on the same vision-capable diffusion runtime.
        recorded.lock().unwrap().clear();
        let mut t2i_gens = runtime
            .generate(vec![DiffusionRequest {
                prompt_tokens: vec![5, 6, 7],
                prompt_positions: Vec::new(),
                vision_token_indices: Vec::new(),
                vision_images: Vec::new(),
                resolution_index: 1,
                total_steps: 1,
                seed: 73,
                core_parameters: BTreeMap::new(),
            }])
            .unwrap();
        let mut t2i_decoded = None;
        while let Some(ev) = t2i_gens[0].events.recv().await {
            if let DiffusionEvent::Completed(img) = ev {
                t2i_decoded = Some(img);
                break;
            }
        }
        let t2i_img = t2i_decoded.expect("expected T2I image");
        assert_eq!((t2i_img.width, t2i_img.height), (32, 16));
        assert_eq!(t2i_img.bytes, vec![73u8; 32 * 16 * 3]);
        {
            let steps = recorded.lock().unwrap();
            assert!(steps.iter().all(|s| s.kind != GraphKind::Vision));
            let enc = steps
                .iter()
                .find(|s| s.kind == GraphKind::DiffusionEncode)
                .unwrap();
            assert_eq!(
                i32::from_le_bytes(enc.uploads["vision_feature_slot"][0..4].try_into().unwrap()),
                -1
            );
            let uploaded_vis_idx: Vec<i32> = enc.uploads["vision_token_indices"]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert!(uploaded_vis_idx.iter().all(|&v| v == -1));
        }

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn diffusion_runtime_releases_image_slot_after_encode_under_feature_slot_backpressure() {
        let (manifest, config) = test_diffusion_vision_manifest_and_config(1, Vec::new(), 200, 256);
        let processor = test_qwen_processor(&config);
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let vision_gate = Arc::new(AtomicBool::new(false));
        let vision_gate_exec = vision_gate.clone();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();
        let exec_manifest = manifest.clone();

        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                let mut exec = MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                );
                exec.recorded = recorded_exec;
                exec.hold_gates.insert(GraphKind::Vision, vision_gate_exec);
                exec.hold_gates
                    .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                Ok(exec)
            },
        )
        .unwrap();

        let make_edit = |seed: u64| {
            let img = make_prepared_qwen_image(&processor, 32, 32, seed as u8, 1..2, 0);
            let n = img.geometry.tokens;
            let mut prompt_tokens = vec![10u32];
            let mut prompt_positions = vec![[0i64, 0, 0]];
            let mut vision_token_indices = vec![-1i32];
            for i in 0..n {
                prompt_tokens.push(200);
                prompt_positions.push([1, 0, i as i64]);
                vision_token_indices.push(i as i32);
            }
            DiffusionRequest {
                prompt_tokens,
                prompt_positions,
                vision_token_indices,
                vision_images: vec![img],
                resolution_index: 0,
                total_steps: 2,
                seed,
                core_parameters: BTreeMap::new(),
            }
        };

        // Submit two edit requests concurrently with feature_slots = 1 and max_active = 2.
        let mut gens = runtime
            .generate(vec![make_edit(101), make_edit(102)])
            .unwrap();

        // 1. Wait until Request 0 has GraphKind::Vision in flight. Request 1 must remain pending
        // because feature_slot 0 is occupied by Request 0.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while recorded
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.kind == GraphKind::Vision)
            .count()
            < 1
        {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for first Vision submission"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Allow worker metrics to settle while Vision is held.
        tokio::time::sleep(Duration::from_millis(10)).await;
        let snap_during_vision = runtime.metrics().snapshot(false);
        assert_eq!(
            snap_during_vision.active, 1,
            "second edit must not be admitted while feature_slot 0 is occupied"
        );
        assert_eq!(
            snap_during_vision.pending, 1,
            "second edit must wait in queue under feature_slots = 1 backpressure"
        );

        // 2. Release Vision while holding DiffusionDenoise. Once Request 0 finishes
        // DiffusionEncode, feature_slot 0 releases immediately and Request 1 is admitted
        // while Request 0 is still held in DiffusionDenoise (before any DiffusionDecode).
        vision_gate.store(true, Ordering::Release);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let snap = runtime.metrics().snapshot(false);
            if snap.active == 2 && snap.pending == 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for second edit admission after DiffusionEncode released image_slot; active={} pending={} recorded={:?}",
                snap.active,
                snap.pending,
                recorded
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|s| s.kind)
                    .collect::<Vec<_>>()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        {
            let steps = recorded.lock().unwrap();
            assert_eq!(
                steps.iter().filter(|s| s.kind == GraphKind::DiffusionDecode).count(),
                0,
                "second edit must be admitted before first edit finishes DiffusionDenoise/Decode"
            );
        }

        // 3. Release DiffusionDenoise and verify both edits run Vision + Encode with slot 0 and complete.
        denoise_gate.store(true, Ordering::Release);
        for (idx, expected_seed) in [(0usize, 101u8), (1usize, 102u8)] {
            let mut done = None;
            while let Some(ev) = gens[idx].events.recv().await {
                match ev {
                    DiffusionEvent::Completed(img) => {
                        done = Some(img);
                        break;
                    }
                    DiffusionEvent::Progress { .. } => {}
                    DiffusionEvent::Error(err) => panic!("unexpected error on req {idx}: {err}"),
                    DiffusionEvent::CompletedVideo(_) => panic!("unexpected video completion"),
                }
            }
            let img = done.expect("expected decoded image");
            assert_eq!(img.bytes, vec![expected_seed; 16 * 16 * 3]);
        }
        {
            let steps = recorded.lock().unwrap();
            let vision_slots: Vec<i32> = steps
                .iter()
                .filter(|s| s.kind == GraphKind::Vision)
                .map(|s| {
                    i32::from_le_bytes(
                        s.uploads["vision_enc_feature_slot"][0..4].try_into().unwrap(),
                    )
                })
                .collect();
            assert_eq!(vision_slots, vec![0, 0]);
            let encode_slots: Vec<i32> = steps
                .iter()
                .filter(|s| s.kind == GraphKind::DiffusionEncode)
                .map(|s| {
                    i32::from_le_bytes(
                        s.uploads["vision_feature_slot"][0..4].try_into().unwrap(),
                    )
                })
                .collect();
            assert_eq!(encode_slots, vec![0, 0]);
        }

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn diffusion_runtime_cancellation_during_vision_releases_slot_and_drains() {
        let (manifest, config) = test_diffusion_vision_manifest_and_config(1, Vec::new(), 200, 256);
        let processor = test_qwen_processor(&config);
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let vision_gate = Arc::new(AtomicBool::new(false));
        let vision_gate_exec = vision_gate.clone();
        let exec_manifest = manifest.clone();

        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                let mut exec = MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                );
                exec.recorded = recorded_exec;
                exec.hold_gates.insert(GraphKind::Vision, vision_gate_exec);
                Ok(exec)
            },
        )
        .unwrap();

        let make_edit = |seed: u64| {
            let img = make_prepared_qwen_image(&processor, 32, 32, seed as u8, 1..2, 0);
            let n = img.geometry.tokens;
            let mut prompt_tokens = vec![10u32];
            let mut prompt_positions = vec![[0i64, 0, 0]];
            let mut vision_token_indices = vec![-1i32];
            for i in 0..n {
                prompt_tokens.push(200);
                prompt_positions.push([1, 0, i as i64]);
                vision_token_indices.push(i as i32);
            }
            DiffusionRequest {
                prompt_tokens,
                prompt_positions,
                vision_token_indices,
                vision_images: vec![img],
                resolution_index: 0,
                total_steps: 1,
                seed,
                core_parameters: BTreeMap::new(),
            }
        };

        // 1. Submit an edit request and wait until its GraphKind::Vision step is in flight.
        let gens_cancel = runtime.generate(vec![make_edit(11)]).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while recorded
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.kind == GraphKind::Vision)
            .count()
            < 1
        {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for Vision submission"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Queue a second edit request that will be cancelled while waiting for feature_slot 0,
        // and a third edit request that must run to completion once the cancelled fence drains.
        let gens_queued_cancel = runtime.generate(vec![make_edit(12)]).unwrap();
        let mut gens_survivor = runtime.generate(vec![make_edit(88)]).unwrap();

        // Cancel both the in-flight Vision request and the queued edit request.
        drop(gens_cancel);
        drop(gens_queued_cancel);

        // Release the held Vision fence; the retired image_slot 0 must return and unblock survivor.
        vision_gate.store(true, Ordering::Release);

        let mut completed = None;
        while let Some(ev) = gens_survivor[0].events.recv().await {
            match ev {
                DiffusionEvent::Completed(img) => {
                    completed = Some(img);
                    break;
                }
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::Error(err) => panic!("survivor failed: {err}"),
                DiffusionEvent::CompletedVideo(_) => panic!("unexpected video completion"),
            }
        }
        let img = completed.expect("survivor edit must complete after cancellation");
        assert_eq!(img.bytes, vec![88u8; 16 * 16 * 3]);

        // Verify the cancelled first request never proceeded to DiffusionEncode.
        {
            let steps = recorded.lock().unwrap();
            assert_eq!(
                steps.iter().filter(|s| s.kind == GraphKind::DiffusionEncode).count(),
                1
            );
            assert_eq!(
                steps.iter().filter(|s| s.kind == GraphKind::DiffusionDecode).count(),
                1
            );
        }

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn diffusion_runtime_decodes_rgba8_output_kind_and_rejects_non_image_outputs() {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(Vec::new());
        // Switch the 16x16 decode output buffer from RGB8 to RGBA8 ([1, 16, 16, 4]).
        let rgba_buf = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "rgb_16x16")
            .unwrap();
        rgba_buf.address = 0x9000_0000;
        rgba_buf.shape = vec![1, 16, 16, 4];
        rgba_buf.strides = vec![16 * 16 * 4, 16 * 4, 4, 1];
        rgba_buf.nbytes = 16 * 16 * 4;
        let decode_16 = config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == "decode_16x16")
            .unwrap();
        decode_16.outputs[0].kind = OutputKind::ImageRgbaU8;

        let catalog = DiffusionCatalog::from_contract(&manifest, &config.contract).unwrap();
        assert_eq!(catalog.resolutions[0].channels(), 4);
        assert_eq!(catalog.resolutions[1].channels(), 3);

        // Non-image output kind on a DiffusionDecode graph must be rejected by DiffusionCatalog.
        let mut bad_config = config.clone();
        bad_config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == "decode_16x16")
            .unwrap()
            .outputs[0]
            .kind = OutputKind::VideoRgbU8;
        assert!(DiffusionCatalog::from_contract(&manifest, &bad_config.contract).is_err());

        let expected_rgba = |w: u32, h: u32, seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            let bias = (seed & 0xff) as u8;
            for y in 0..h {
                for x in 0..w {
                    out.push(((x * 11) as u8).wrapping_add(bias));
                    out.push(((y * 13) as u8).wrapping_add(bias));
                    out.push((((x + y) * 7) as u8).wrapping_add(bias));
                    out.push(if (x + y) % 3 == 0 { 0 } else if (x + y) % 3 == 1 { 128 } else { 255 });
                }
            }
            out
        };

        let exec_manifest = manifest.clone();
        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                Ok(MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(expected_rgba),
                ))
            },
        )
        .unwrap();

        let mut gens = runtime
            .generate(vec![DiffusionRequest {
                prompt_tokens: vec![1, 2, 3],
                prompt_positions: Vec::new(),
                vision_token_indices: Vec::new(),
                vision_images: Vec::new(),
                resolution_index: 0,
                total_steps: 2,
                seed: 19,
                core_parameters: BTreeMap::new(),
            }])
            .unwrap();

        let mut completed = None;
        while let Some(ev) = gens[0].events.recv().await {
            match ev {
                DiffusionEvent::Completed(img) => {
                    completed = Some(img);
                    break;
                }
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::Error(err) => panic!("unexpected RGBA8 diffusion error: {err}"),
                DiffusionEvent::CompletedVideo(_) => panic!("unexpected video completion"),
            }
        }
        let img = completed.expect("expected RGBA8 decoded image");
        assert_eq!((img.width, img.height, img.channels), (16, 16, 4));
        assert_eq!(img.bytes, expected_rgba(16, 16, 19));

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    struct TestDiffusionSleep {
        status: Mutex<SleepStatus>,
        sleep_calls: std::sync::atomic::AtomicUsize,
        wake_calls: std::sync::atomic::AtomicUsize,
        undrained: AtomicBool,
        next_sleep_err: Mutex<Option<Error>>,
        next_wake_err: Mutex<Option<Error>>,
    }

    impl TestDiffusionSleep {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                status: Mutex::new(SleepStatus::default()),
                sleep_calls: std::sync::atomic::AtomicUsize::new(0),
                wake_calls: std::sync::atomic::AtomicUsize::new(0),
                undrained: AtomicBool::new(false),
                next_sleep_err: Mutex::new(None),
                next_wake_err: Mutex::new(None),
            })
        }
    }

    impl SleepController for TestDiffusionSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            self.sleep_calls.fetch_add(1, Ordering::AcqRel);
            if let Some(err) = self.next_sleep_err.lock().unwrap().take() {
                return Err(err);
            }
            let host_backup_bytes = if level == SleepLevel::Level1 { 1 << 20 } else { 0 };
            let outcome = SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 2 << 20,
                kept_mapped_bytes: 64 << 10,
                host_backup_bytes,
            };
            *self.status.lock().unwrap() = SleepStatus {
                is_sleeping: true,
                level: Some(level.as_u8()),
                reclaimed_bytes: outcome.reclaimed_bytes,
                kept_mapped_bytes: outcome.kept_mapped_bytes,
                host_backup_bytes: outcome.host_backup_bytes,
            };
            Ok(outcome)
        }

        fn wake(&self) -> Result<WakeOutcome> {
            self.wake_calls.fetch_add(1, Ordering::AcqRel);
            if let Some(err) = self.next_wake_err.lock().unwrap().take() {
                return Err(err);
            }
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 2 << 20,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }

        fn has_undrained_work(&self) -> bool {
            self.undrained.load(Ordering::Acquire)
        }
    }

    fn simple_diffusion_request(seed: u64) -> DiffusionRequest {
        DiffusionRequest {
            prompt_tokens: vec![1, 2, 3],
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: 0,
            total_steps: 2,
            seed,
            core_parameters: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn diffusion_sleep_drains_in_flight_steps_and_resumes_after_wake() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();
        let sync_idle_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sync_idle_exec = sync_idle_calls.clone();

        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                    );
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                    exec.sync_idle_calls = sync_idle_exec;
                    Ok(exec)
                },
            )
            .unwrap(),
        );

        // Unconfigured runtime fails closed with Feature admission error.
        let unconfigured = runtime.validate_sleep(SleepLevel::Level1).unwrap_err();
        assert!(matches!(unconfigured, Error::Admission(AdmissionError::Feature(_))));
        let unconfigured_sleep = runtime
            .sleep(SleepLevel::Level1, Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(
            unconfigured_sleep,
            Error::Admission(AdmissionError::Feature(_))
        ));

        let controller = TestDiffusionSleep::new();
        runtime.attach_sleep_controller(controller.clone());
        runtime.validate_sleep(SleepLevel::Level1).unwrap();

        let mut gens = runtime.generate(vec![simple_diffusion_request(41)]).unwrap();

        // Wait until DiffusionDenoise is submitted and held in flight.
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise),
            "expected DiffusionDenoise in flight before sleep"
        );

        let rt_sleep = runtime.clone();
        let sleep_task = tokio::task::spawn_blocking(move || {
            rt_sleep.sleep(SleepLevel::Level1, Duration::from_secs(5))
        });

        // Sleep must wait for the held step to drain before invoking SleepController::sleep.
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(controller.sleep_calls.load(Ordering::Acquire), 0);
        assert!(!runtime.sleep_status().is_sleeping);

        denoise_gate.store(true, Ordering::Release);

        let mut completed = None;
        while let Some(ev) = gens[0].events.recv().await {
            if let DiffusionEvent::Completed(img) = ev {
                completed = Some(img);
                break;
            }
        }
        let img = completed.expect("in-flight diffusion request must finish during sleep drain");
        assert_eq!(img.bytes, vec![41u8; 16 * 16 * 3]);

        let report = sleep_task.await.unwrap().unwrap();
        assert_eq!(report.level, 1);
        assert_eq!(report.reclaimed_bytes, 2 << 20);
        assert_eq!(report.kept_mapped_bytes, 64 << 10);
        assert_eq!(report.host_backup_bytes, 1 << 20);
        assert_eq!(report.evicted_checkpoints, 0);
        assert_eq!(report.evicted_pages, 0);
        assert_eq!(sync_idle_calls.load(Ordering::Acquire), 1);
        assert_eq!(controller.sleep_calls.load(Ordering::Acquire), 1);
        assert!(runtime.sleep_status().is_sleeping);
        assert!(runtime.healthy());

        // New requests fail closed while sleeping.
        let while_sleeping = match runtime.generate(vec![simple_diffusion_request(42)]) {
            Ok(_) => panic!("expected rejection while sleeping"),
            Err(err) => err,
        };
        assert!(matches!(
            while_sleeping,
            Error::Admission(AdmissionError::Unavailable(_))
        ));
        assert!(while_sleeping.to_string().contains("sleeping"));

        // Idempotent Level1 sleep does not re-invoke SleepController::sleep.
        let again = runtime.sleep(SleepLevel::Level1, Duration::from_secs(1)).unwrap();
        assert_eq!(again.level, 1);
        assert_eq!(controller.sleep_calls.load(Ordering::Acquire), 1);

        // Level1 -> Level2 downgrade succeeds; Level2 -> Level1 is rejected.
        let downgraded = runtime.sleep(SleepLevel::Level2, Duration::from_secs(1)).unwrap();
        assert_eq!(downgraded.level, 2);
        assert_eq!(downgraded.host_backup_bytes, 0);
        assert_eq!(controller.sleep_calls.load(Ordering::Acquire), 2);
        assert_eq!(runtime.sleep_status().level, Some(2));

        let invalid_upgrade = runtime.validate_sleep(SleepLevel::Level1).unwrap_err();
        assert!(matches!(
            invalid_upgrade,
            Error::Admission(AdmissionError::Invalid(_))
        ));
        let invalid_upgrade_cmd = runtime
            .sleep(SleepLevel::Level1, Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(
            invalid_upgrade_cmd,
            Error::Admission(AdmissionError::Invalid(_))
        ));

        // Wake restores execution and second wake is idempotent.
        let wake = runtime.wake_up().unwrap();
        assert_eq!(wake.restored_bytes, 2 << 20);
        assert!(!runtime.sleep_status().is_sleeping);
        let wake_again = runtime.wake_up().unwrap();
        assert_eq!(wake_again.restored_bytes, 0);
        assert_eq!(controller.wake_calls.load(Ordering::Acquire), 1);

        // Post-wake generation completes normally.
        let mut after = runtime.generate(vec![simple_diffusion_request(55)]).unwrap();
        let mut completed_after = None;
        while let Some(ev) = after[0].events.recv().await {
            if let DiffusionEvent::Completed(img) = ev {
                completed_after = Some(img);
                break;
            }
        }
        assert_eq!(
            completed_after.expect("post-wake image").bytes,
            vec![55u8; 16 * 16 * 3]
        );

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn diffusion_sleep_timeout_returns_conflict_and_preserves_awake_state() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let denoise_gate_exec = denoise_gate.clone();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();

        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                    );
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(GraphKind::DiffusionDenoise, denoise_gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let controller = TestDiffusionSleep::new();
        runtime.attach_sleep_controller(controller.clone());

        let mut gens = runtime.generate(vec![simple_diffusion_request(13)]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let err = runtime
            .sleep(SleepLevel::Level1, Duration::from_millis(40))
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Conflict(_))));
        assert_eq!(controller.sleep_calls.load(Ordering::Acquire), 0);
        assert!(!runtime.sleep_status().is_sleeping);
        assert!(runtime.healthy());

        denoise_gate.store(true, Ordering::Release);
        let mut completed = None;
        while let Some(ev) = gens[0].events.recv().await {
            if let DiffusionEvent::Completed(img) = ev {
                completed = Some(img);
                break;
            }
        }
        assert_eq!(
            completed.expect("held request completes").bytes,
            vec![13u8; 16 * 16 * 3]
        );

        // AdmissionPauseGuard::reopen() must restore direct admission after drain timeout.
        let mut after_timeout = runtime.generate(vec![simple_diffusion_request(29)]).unwrap();
        let mut completed_after = None;
        while let Some(ev) = after_timeout[0].events.recv().await {
            if let DiffusionEvent::Completed(img) = ev {
                completed_after = Some(img);
                break;
            }
        }
        assert_eq!(
            completed_after.expect("post-timeout request completes").bytes,
            vec![29u8; 16 * 16 * 3]
        );

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[test]
    fn diffusion_sleep_multi_rank_aggregation_rollbacks_and_undrained_shutdown() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());

        // 1. Multi-host + async_transfers is rejected with Feature error.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    );
                    exec.multi_host = true;
                    exec.async_transfers = true;
                    Ok(exec)
                },
            )
            .unwrap();
            runtime.attach_sleep_controller(TestDiffusionSleep::new());
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(1))
                .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
            assert!(err.to_string().contains("async_transfers"));
            assert!(runtime.healthy());
            assert!(runtime.close().drained);
        }

        // 2. Peer byte aggregation + sleep/wake rollback on local AdmissionError + undrained shutdown.
        {
            let peer_sleep_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let peer_downgrade_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let peer_wake_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let ps = peer_sleep_calls.clone();
            let pd = peer_downgrade_calls.clone();
            let pw = peer_wake_calls.clone();
            let exec_manifest = manifest.clone();

            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    );
                    exec.peer_sleep_calls = ps;
                    exec.peer_downgrade_calls = pd;
                    exec.peer_wake_calls = pw;
                    exec.peer_sleep_outcome = Some(SleepOutcome {
                        level: 1,
                        reclaimed_bytes: 3 << 20,
                        kept_mapped_bytes: 32 << 10,
                        host_backup_bytes: 3 << 20,
                    });
                    exec.peer_wake_outcome = Some(WakeOutcome {
                        restored_bytes: 3 << 20,
                    });
                    Ok(exec)
                },
            )
            .unwrap();
            let controller = TestDiffusionSleep::new();
            runtime.attach_sleep_controller(controller.clone());

            // Local sleep admission OOM rolls back already-sleeping peers.
            *controller.next_sleep_err.lock().unwrap() = Some(Error::admission(
                AdmissionError::Capacity,
                "simulated host backup OOM",
            ));
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(1))
                .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
            assert_eq!(peer_sleep_calls.load(Ordering::Acquire), 1);
            assert_eq!(peer_wake_calls.load(Ordering::Acquire), 1);
            assert!(!runtime.sleep_status().is_sleeping);
            assert!(runtime.healthy());

            // AdmissionPauseGuard::reopen() must restore direct admission after local rollback.
            let mut after_local_rb = runtime.generate(vec![simple_diffusion_request(31)]).unwrap();
            let mut saw_completed = false;
            while let Some(ev) = after_local_rb[0].events.blocking_recv() {
                if matches!(ev, DiffusionEvent::Completed(_)) {
                    saw_completed = true;
                    break;
                }
            }
            assert!(
                saw_completed,
                "direct generate must succeed after local sleep rollback"
            );

            // Successful multi-rank sleep sums local + peer bytes.
            let report = runtime.sleep(SleepLevel::Level1, Duration::from_secs(1)).unwrap();
            assert_eq!(report.reclaimed_bytes, (2 << 20) + (3 << 20));
            assert_eq!(report.kept_mapped_bytes, (64 << 10) + (32 << 10));
            assert_eq!(report.host_backup_bytes, (1 << 20) + (3 << 20));
            assert_eq!(peer_sleep_calls.load(Ordering::Acquire), 2);

            // Local wake admission OOM re-sleeps already-awake peers and keeps runtime sleeping.
            *controller.next_wake_err.lock().unwrap() = Some(Error::admission(
                AdmissionError::Capacity,
                "simulated CUDA wake OOM",
            ));
            let err = runtime.wake_up().unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
            assert_eq!(peer_wake_calls.load(Ordering::Acquire), 2);
            assert_eq!(peer_sleep_calls.load(Ordering::Acquire), 3);
            assert!(runtime.sleep_status().is_sleeping);
            assert!(runtime.healthy());

            // Downgrade delegates to peers.
            let downgraded = runtime.sleep(SleepLevel::Level2, Duration::from_secs(1)).unwrap();
            assert_eq!(downgraded.level, 2);
            assert_eq!(peer_downgrade_calls.load(Ordering::Acquire), 1);

            // Successful wake sums local + peer restored bytes.
            let wake = runtime.wake_up().unwrap();
            assert_eq!(wake.restored_bytes, (2 << 20) + (3 << 20));
            assert!(!runtime.sleep_status().is_sleeping);

            // Undrained sleep controller work marks shutdown.drained = false.
            controller.undrained.store(true, Ordering::Release);
            let shutdown = runtime.close();
            assert!(!shutdown.drained);
            assert!(shutdown.error.is_none());
        }

        // 2b. Peer sleep AdmissionError reopens direct admission without wedging generate().
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![7u8; (w * h * 3) as usize]),
                    );
                    exec.peer_sleep_result = Some(Err(Error::admission(
                        AdmissionError::Capacity,
                        "simulated peer host backup OOM",
                    )));
                    Ok(exec)
                },
            )
            .unwrap();
            runtime.attach_sleep_controller(TestDiffusionSleep::new());
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(1))
                .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
            assert!(!runtime.sleep_status().is_sleeping);
            assert!(runtime.healthy());

            let mut after_peer_rb = runtime.generate(vec![simple_diffusion_request(41)]).unwrap();
            let mut saw_completed = false;
            while let Some(ev) = after_peer_rb[0].events.blocking_recv() {
                if matches!(ev, DiffusionEvent::Completed(_)) {
                    saw_completed = true;
                    break;
                }
            }
            assert!(
                saw_completed,
                "direct generate must succeed after peer sleep rejection"
            );
            assert!(runtime.close().drained);
        }

        // 3. Fatal ExecutionError on sleep clears healthy() before returning error.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap();
            let controller = TestDiffusionSleep::new();
            *controller.next_sleep_err.lock().unwrap() = Some(Error::execution(
                ExecutionError::Worker,
                "simulated fatal VMM fault",
            ));
            runtime.attach_sleep_controller(controller);
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(1))
                .unwrap_err();
            assert!(matches!(err, Error::Execution(_)));
            assert!(!runtime.healthy());
            let shutdown = runtime.close();
            assert!(shutdown.error.is_some());
        }

        // 4. Peer downgrade failure after local commit fails closed with ExecutionError.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    );
                    exec.peer_sleep_outcome = Some(SleepOutcome {
                        level: 1,
                        reclaimed_bytes: 1 << 20,
                        kept_mapped_bytes: 0,
                        host_backup_bytes: 1 << 20,
                    });
                    exec.peer_downgrade_result = Some(Err(Error::admission(
                        AdmissionError::Unavailable,
                        "peer disconnected during downgrade",
                    )));
                    Ok(exec)
                },
            )
            .unwrap();
            runtime.attach_sleep_controller(TestDiffusionSleep::new());
            runtime.sleep(SleepLevel::Level1, Duration::from_secs(1)).unwrap();
            let err = runtime
                .sleep(SleepLevel::Level2, Duration::from_secs(1))
                .unwrap_err();
            assert!(matches!(err, Error::Execution(_)));
            assert!(!runtime.healthy());
            let shutdown = runtime.close();
            assert!(shutdown.error.is_some());
        }
    }

    #[test]
    fn diffusion_sleep_idle_admin_unconfigured_wake_single_attach_close_while_asleep_and_panic_safety() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());

        // 1. Unconfigured wake_up() returns Feature error (not Ok(0)).
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap();
            let err = runtime.wake_up().unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
            assert!(runtime.healthy());
            assert!(runtime.close().drained);
        }

        // 2. Idle sleep without any requests wakes worker cleanly, ignores second controller attach,
        //    and close() while sleeping drains cleanly.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap();
            let first = TestDiffusionSleep::new();
            let second = TestDiffusionSleep::new();
            runtime.attach_sleep_controller(first.clone());
            runtime.attach_sleep_controller(second.clone());

            let report = runtime.sleep(SleepLevel::Level1, Duration::from_secs(2)).unwrap();
            assert_eq!(report.level, 1);
            assert_eq!(first.sleep_calls.load(Ordering::Acquire), 1);
            assert_eq!(second.sleep_calls.load(Ordering::Acquire), 0);
            assert!(runtime.sleep_status().is_sleeping);

            // Closing while asleep drains cleanly without hanging.
            let shutdown = runtime.close();
            assert!(shutdown.drained);
            assert!(shutdown.error.is_none());
        }

        // 3. Panic inside SleepController::sleep marks healthy=false BEFORE returning reply error.
        {
            struct PanickingSleep;
            impl SleepController for PanickingSleep {
                fn validate(&self, _level: SleepLevel) -> Result<()> {
                    Ok(())
                }
                fn sleep(&self, _level: SleepLevel) -> Result<SleepOutcome> {
                    panic!("simulated controller panic after peer commit");
                }
                fn wake(&self) -> Result<WakeOutcome> {
                    Ok(WakeOutcome { restored_bytes: 0 })
                }
                fn status(&self) -> SleepStatus {
                    SleepStatus::default()
                }
            }

            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    );
                    exec.peer_sleep_outcome = Some(SleepOutcome {
                        level: 1,
                        reclaimed_bytes: 1 << 20,
                        kept_mapped_bytes: 0,
                        host_backup_bytes: 1 << 20,
                    });
                    Ok(exec)
                },
            )
            .unwrap();
            runtime.attach_sleep_controller(Arc::new(PanickingSleep));
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(2))
                .unwrap_err();
            assert!(matches!(err, Error::Execution(_)));
            // Must already be unhealthy and keep admission closed at the instant the caller receives the reply.
            assert!(!runtime.healthy());
            assert!(!runtime.admission_gate.lock().unwrap().accepting);
            assert!(runtime.sleep_or_transitioning());
            let shutdown = runtime.close();
            assert!(shutdown.error.is_some());
        }

        // 4. Failed peer compensation rollback after local AdmissionError is fatal at reply time.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    let mut exec = MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    );
                    exec.peer_sleep_outcome = Some(SleepOutcome {
                        level: 1,
                        reclaimed_bytes: 1 << 20,
                        kept_mapped_bytes: 0,
                        host_backup_bytes: 1 << 20,
                    });
                    exec.peer_wake_result = Some(Err(Error::execution(
                        ExecutionError::Worker,
                        "peer wake rollback failed",
                    )));
                    Ok(exec)
                },
            )
            .unwrap();
            let controller = TestDiffusionSleep::new();
            *controller.next_sleep_err.lock().unwrap() = Some(Error::admission(
                AdmissionError::Capacity,
                "local host backup OOM",
            ));
            runtime.attach_sleep_controller(controller);
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(2))
                .unwrap_err();
            assert!(matches!(err, Error::Execution(_)));
            assert!(!runtime.healthy());
            let shutdown = runtime.close();
            assert!(shutdown.error.is_some());
        }
    }

    #[test]
    fn diffusion_health_phase_versioning_retries_across_full_sleep_wake_aba_cycle() {
        let phase = Arc::new(AtomicU64::new(SLEEP_PHASE_AWAKE));
        let strict_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let phase_in_strict = phase.clone();
        let strict_counter = strict_calls.clone();

        // Simulate a probe that reads Awake (gen=0), pauses while a full sleep -> wake
        // cycle completes (ending back at Awake with gen=4), fails its stale strict check,
        // and retries against the new generation where the channel is healthy again.
        let healthy = check_transfer_health_with_phase(
            phase.as_ref(),
            || {
                let n = strict_counter.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    set_sleep_phase(&phase_in_strict, SLEEP_PHASE_TRANSITIONING);
                    set_sleep_phase(&phase_in_strict, SLEEP_PHASE_SLEEPING);
                    set_sleep_phase(&phase_in_strict, SLEEP_PHASE_TRANSITIONING);
                    set_sleep_phase(&phase_in_strict, SLEEP_PHASE_AWAKE);
                    false
                } else {
                    true
                }
            },
            || false,
        );
        assert!(healthy);
        assert_eq!(strict_calls.load(Ordering::Acquire), 2);

        // When no phase transition occurred, a strict failure must return false immediately.
        let unchanged = check_transfer_health_with_phase(phase.as_ref(), || false, || true);
        assert!(!unchanged);
    }

    #[test]
    fn diffusion_sleep_non_admission_error_is_fatal_and_unhealthy_unconfigured_returns_feature() {
        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());

        // 1. A non-Admission error (e.g. Error::Frontend) from controller.sleep() is treated as
        //    fatal: worker marks healthy=false BEFORE replying and keeps admission closed.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config.clone(),
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap();
            let controller = TestDiffusionSleep::new();
            *controller.next_sleep_err.lock().unwrap() = Some(Error::Frontend(
                crate::error::FrontendError::Asset(Failure::new(
                    "simulated non-admission controller error",
                )),
            ));
            runtime.attach_sleep_controller(controller);
            let err = runtime
                .sleep(SleepLevel::Level1, Duration::from_secs(2))
                .unwrap_err();
            assert!(!matches!(err, Error::Admission(_)));
            assert!(!runtime.healthy());
            assert!(!runtime.admission_gate.lock().unwrap().accepting);
            assert!(runtime.sleep_or_transitioning());
            let shutdown = runtime.close();
            assert!(shutdown.error.is_some());
        }

        // 2. An unhealthy runtime with no attached sleep controller still returns Feature (400)
        //    on validate_sleep, validate_wake, sleep, and wake_up.
        {
            let exec_manifest = manifest.clone();
            let runtime = DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, _| vec![0u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap();
            runtime.request_stop();
            assert!(!runtime.healthy());
            assert!(matches!(
                runtime.validate_sleep(SleepLevel::Level1).unwrap_err(),
                Error::Admission(AdmissionError::Feature(_))
            ));
            assert!(matches!(
                runtime.validate_wake().unwrap_err(),
                Error::Admission(AdmissionError::Feature(_))
            ));
            assert!(matches!(
                runtime.sleep(SleepLevel::Level1, Duration::from_secs(1)).unwrap_err(),
                Error::Admission(AdmissionError::Feature(_))
            ));
            assert!(matches!(
                runtime.wake_up().unwrap_err(),
                Error::Admission(AdmissionError::Feature(_))
            ));
            let _ = runtime.close();
        }
    }
}
