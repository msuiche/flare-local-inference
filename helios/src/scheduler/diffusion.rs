/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic multi-stage diffusion graph scheduling with CUDA-fenced retirement.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::{
    Fence, PolicyConfig, PrefixCheckpointCache, RequestHandle, RequestScheduler,
    SchedulerCapabilities, SchedulerLimits, SchedulerStats, Slot, Submission, SubmissionPayload,
    TimingOrigin, cache_memory, cost, policy, refresh, rounds, service,
    utility::{LaneValue, ServicePrice, ValueRate, best_cohort, best_two_stage_cohort},
};
use crate::{
    Result, Shutdown,
    execution::{CompletionRecord, ExecutionManifest, ExecutionTiming, GraphKind, REQUEST_LANES},
    model::{CoreCapabilities, VisionCapabilities, contract::PreparedContract},
};

const SCORE_TIE_REL_EPS: f64 = 1e-12;

/// Tuning parameters for `DiffusionScheduler`.
///
/// Uses a unified solo-work-millisecond service price (`maximum_rate = 1.0`,
/// initial active count `1` so earlier waiting requests strictly dominate newer
/// arrivals) combined with remaining-time completion rate `job_value / R_i`,
/// per-step delivery fairness and step-age pricing for streaming progress and
/// partial-image output, two-stage `Encode -> Denoise` lookahead, exact-horizon
/// `B > 1` coalescing bonuses, and terminal `Decode` retirement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffusionPolicyConfig {
    pub job_value: f64,
    pub fairness: f64,
    pub delivery_fairness: f64,
    pub step_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub terminal_decode_priority: bool,
    pub two_stage_lookahead: bool,
    pub coalescing_enabled: bool,
}

/// Keep default values in sync with `DiffusionUtilityConfig` in
/// `scripts/scheduling_sim/diffusion.py` and the defaults table in
/// `docs/scheduling-runtime-design.md`.
impl Default for DiffusionPolicyConfig {
    fn default() -> Self {
        Self {
            job_value: 1000.0,
            fairness: 15.2,
            delivery_fairness: 4.0,
            step_age_price: 0.01,
            adaptation_ms: 40_000.0,
            estimate_ttl_ns: 30_000_000_000,
            terminal_decode_priority: true,
            two_stage_lookahead: true,
            coalescing_enabled: true,
        }
    }
}

impl DiffusionPolicyConfig {
    /// Favor completion time, makespan, and `B > 1` batching without per-step
    /// delivery diversion, while retaining solo-work fairness so long requests
    /// do not starve under continuous short arrivals.
    pub fn throughput() -> Self {
        Self {
            delivery_fairness: 0.0,
            step_age_price: 0.0,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.job_value.is_finite()
            || self.job_value <= 0.0
            || !self.fairness.is_finite()
            || self.fairness < 0.0
            || !self.delivery_fairness.is_finite()
            || self.delivery_fairness < 0.0
            || !self.step_age_price.is_finite()
            || self.step_age_price < 0.0
            || !self.adaptation_ms.is_finite()
            || self.adaptation_ms <= 0.0
            || self.estimate_ttl_ns == 0
        {
            return Err(
                "invalid diffusion scheduler utility coefficients or estimation intervals".into(),
            );
        }
        Ok(())
    }
}

/// Shape key indexing measured GPU replay durations for diffusion graphs.
///
/// `profile` is prompt token capacity for `DiffusionEncode`, patch token count
/// for `DiffusionDenoise`, and resolution index for `DiffusionDecode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DiffusionCostKey {
    pub kind: GraphKind,
    pub profile: u32,
    pub batch: usize,
}

/// Prepared diffusion graph metadata extracted from `ExecutionManifest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionGraphEntry {
    pub graph_index: usize,
    pub kind: GraphKind,
    pub profile: u32,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub output_width: u32,
    pub output_height: u32,
    pub has_output_bindings: bool,
}

impl DiffusionGraphEntry {
    pub fn cost_key(self) -> DiffusionCostKey {
        DiffusionCostKey {
            kind: self.kind,
            profile: self.profile,
            batch: self.batch_capacity,
        }
    }
}

/// Media kind carried by a prepared `DiffusionDecode` output variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffusionOutputKind {
    Image { channels: u8 },
    Video { frames: u32, fps: u32, has_audio: bool },
}

/// Output geometry and latent patch-token count derived from a `DiffusionDecode` port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionResolution {
    pub width: u32,
    pub height: u32,
    pub patch_tokens: u64,
    pub output_kind: DiffusionOutputKind,
}

impl DiffusionResolution {
    pub const fn is_video(self) -> bool {
        matches!(self.output_kind, DiffusionOutputKind::Video { .. })
    }

    pub const fn channels(self) -> u8 {
        match self.output_kind {
            DiffusionOutputKind::Image { channels } => channels,
            DiffusionOutputKind::Video { .. } => 0,
        }
    }

    pub const fn frames(self) -> u32 {
        match self.output_kind {
            DiffusionOutputKind::Image { .. } => 1,
            DiffusionOutputKind::Video { frames, .. } => frames,
        }
    }

    pub const fn fps(self) -> u32 {
        match self.output_kind {
            DiffusionOutputKind::Image { .. } => 0,
            DiffusionOutputKind::Video { fps, .. } => fps,
        }
    }
}

/// Validated diffusion graph catalog enumerated from an `ExecutionManifest`
/// and its `PreparedContract` via `CoreCapabilities`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffusionCatalog {
    pub max_active: usize,
    pub state_rows: usize,
    pub state_rows_per_request: usize,
    pub resolutions: Vec<DiffusionResolution>,
    pub output_buffers: Vec<String>,
    pub audio_outputs: Vec<Option<crate::model::AudioOutputSpec>>,
    pub image_variant_count: usize,
    pub min_steps: u32,
    pub max_steps: u32,
    pub default_steps: u32,
    pub default_resolution: usize,
    pub default_video_resolution: Option<usize>,
    pub encode_graphs: Vec<DiffusionGraphEntry>,
    pub denoise_graphs: Vec<DiffusionGraphEntry>,
    pub decode_graphs: Vec<DiffusionGraphEntry>,
    pub supports_vision: bool,
    pub vision: VisionCapabilities,
    pub vision_graphs: Vec<(usize, usize)>,
}

impl DiffusionCatalog {
    pub fn from_contract(
        manifest: &ExecutionManifest,
        contract: &PreparedContract,
    ) -> Result<Self> {
        let capabilities = CoreCapabilities::from_contract(contract, manifest)?;
        let bounds = capabilities
            .iteration_bounds
            .ok_or("diffusion catalog requires iteration_bounds")?;
        bounds.validate()?;
        if !(1..=REQUEST_LANES).contains(&manifest.max_active) {
            return Err("diffusion catalog max_active must be within 1..=64".into());
        }
        let state_rows = manifest.request_capacity();
        if state_rows < manifest.max_active || state_rows > REQUEST_LANES {
            return Err("diffusion catalog state_rows must cover max_active within 1..=64".into());
        }
        if capabilities.image_outputs.is_empty() && capabilities.video_outputs.is_empty() {
            return Err(
                "diffusion catalog declares no image or video output variants".into(),
            );
        }

        let image_variant_count = capabilities.image_outputs.len();
        let default_video_resolution = capabilities
            .default_video_output_index()
            .map(|idx| image_variant_count + idx);
        let default_resolution = capabilities
            .default_image_output_index()
            .or(default_video_resolution)
            .ok_or("diffusion catalog lacks a default output variant")?;

        let total_variants = image_variant_count + capabilities.video_outputs.len();
        let mut resolutions = Vec::with_capacity(total_variants);
        let mut output_buffers = Vec::with_capacity(total_variants);
        let mut audio_outputs = Vec::with_capacity(total_variants);
        let mut decode_graph_to_variant = std::collections::HashMap::with_capacity(total_variants);

        let mut seen_image_resolutions = HashSet::with_capacity(image_variant_count);
        for variant in &capabilities.image_outputs {
            let descriptor = manifest
                .graphs
                .get(variant.graph_index)
                .ok_or("image output variant references an unknown graph index")?;
            if descriptor.kind != GraphKind::DiffusionDecode {
                return Err(
                    "diffusion catalog image outputs must belong to diffusion_decode graphs".into(),
                );
            }
            if !seen_image_resolutions.insert((variant.width, variant.height)) {
                return Err(format!(
                    "duplicate diffusion image resolution {}x{}",
                    variant.width, variant.height
                )
                .into());
            }
            let channels = match variant.kind {
                crate::model::contract::OutputKind::ImageRgbU8 => 3u8,
                crate::model::contract::OutputKind::ImageRgbaU8 => 4u8,
                other => {
                    return Err(format!(
                        "diffusion catalog image output requires IMAGE_RGB_U8 or IMAGE_RGBA_U8, got {other:?}"
                    )
                    .into());
                }
            };
            let res_idx = resolutions.len();
            if decode_graph_to_variant.insert(variant.graph_index, res_idx).is_some() {
                return Err("diffusion_decode graph declares multiple primary output variants".into());
            }
            resolutions.push(DiffusionResolution {
                width: variant.width,
                height: variant.height,
                patch_tokens: variant.patch_tokens,
                output_kind: DiffusionOutputKind::Image { channels },
            });
            output_buffers.push(variant.buffer.clone());
            audio_outputs.push(None);
        }

        capabilities.validate_unique_video_variants(manifest)?;
        for variant in &capabilities.video_outputs {
            let descriptor = manifest
                .graphs
                .get(variant.graph_index)
                .ok_or("video output variant references an unknown graph index")?;
            if descriptor.kind != GraphKind::DiffusionDecode {
                return Err(
                    "diffusion catalog video outputs must belong to diffusion_decode graphs".into(),
                );
            }
            let res_idx = resolutions.len();
            if decode_graph_to_variant.insert(variant.graph_index, res_idx).is_some() {
                return Err("diffusion_decode graph declares multiple primary output variants".into());
            }
            resolutions.push(DiffusionResolution {
                width: variant.width,
                height: variant.height,
                patch_tokens: variant.patch_tokens,
                output_kind: DiffusionOutputKind::Video {
                    frames: variant.frames,
                    fps: variant.fps,
                    has_audio: variant.audio.is_some(),
                },
            });
            output_buffers.push(variant.buffer.clone());
            audio_outputs.push(variant.audio.clone());
        }

        let mut encode_graphs = Vec::new();
        let mut denoise_graphs = Vec::new();
        let mut decode_graphs = Vec::new();
        let mut vision_graphs = Vec::new();
        let supports_vision = capabilities.image_editing;
        let mut seen_keys = HashSet::with_capacity(manifest.graphs.len());

        for (graph_index, graph) in manifest.graphs.iter().enumerate() {
            if graph.kind == GraphKind::Vision && supports_vision {
                if graph.batch_capacity != 1 || graph.token_capacity == 0 {
                    return Err("vision graphs require batch_capacity == 1 and positive token_capacity".into());
                }
                let profile = u32::try_from(graph.token_capacity)
                    .map_err(|_| "vision graph token_capacity exceeds u32")?;
                let key = DiffusionCostKey {
                    kind: GraphKind::Vision,
                    profile,
                    batch: 1,
                };
                if !seen_keys.insert(key) {
                    return Err("prepared diffusion vision graphs require unique patch capacities".into());
                }
                vision_graphs.push((graph_index, graph.token_capacity));
                continue;
            }
            if !graph.kind.is_diffusion() {
                continue;
            }
            if !(1..=state_rows).contains(&graph.batch_capacity) || graph.token_capacity == 0 {
                return Err("invalid diffusion graph batch or token capacity".into());
            }
            let entry = match graph.kind {
                GraphKind::DiffusionEncode => {
                    if graph.batch_capacity != 1 {
                        return Err("diffusion_encode graphs require batch_capacity == 1".into());
                    }
                    let profile = u32::try_from(graph.token_capacity)
                        .map_err(|_| "diffusion_encode token_capacity exceeds u32")?;
                    DiffusionGraphEntry {
                        graph_index,
                        kind: graph.kind,
                        profile,
                        batch_capacity: graph.batch_capacity,
                        token_capacity: graph.token_capacity,
                        output_width: 0,
                        output_height: 0,
                        has_output_bindings: !graph.output_bindings.is_empty(),
                    }
                }
                GraphKind::DiffusionDenoise => {
                    if !resolutions
                        .iter()
                        .any(|res| res.patch_tokens == graph.token_capacity as u64)
                    {
                        return Err(format!(
                            "diffusion_denoise graph {} token_capacity {} matches no declared decode resolution",
                            graph.name, graph.token_capacity
                        )
                        .into());
                    }
                    let profile = u32::try_from(graph.token_capacity)
                        .map_err(|_| "diffusion_denoise token_capacity exceeds u32")?;
                    DiffusionGraphEntry {
                        graph_index,
                        kind: graph.kind,
                        profile,
                        batch_capacity: graph.batch_capacity,
                        token_capacity: graph.token_capacity,
                        output_width: 0,
                        output_height: 0,
                        has_output_bindings: !graph.output_bindings.is_empty(),
                    }
                }
                GraphKind::DiffusionDecode => {
                    if graph.batch_capacity != 1 {
                        return Err("diffusion_decode graphs require batch_capacity == 1".into());
                    }
                    let res_idx = decode_graph_to_variant
                        .get(&graph_index)
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "diffusion_decode graph {} lacks an image or video output binding",
                                graph.name
                            )
                        })?;
                    let res = resolutions[res_idx];
                    let profile = u32::try_from(res_idx)
                        .map_err(|_| "resolution index exceeds u32")?;
                    DiffusionGraphEntry {
                        graph_index,
                        kind: graph.kind,
                        profile,
                        batch_capacity: graph.batch_capacity,
                        token_capacity: graph.token_capacity,
                        output_width: res.width,
                        output_height: res.height,
                        has_output_bindings: !graph.output_bindings.is_empty(),
                    }
                }
                _ => unreachable!(),
            };
            if !seen_keys.insert(entry.cost_key()) {
                return Err("prepared diffusion graphs require unique (kind, profile, batch) shapes".into());
            }
            match entry.kind {
                GraphKind::DiffusionEncode => encode_graphs.push(entry),
                GraphKind::DiffusionDenoise => denoise_graphs.push(entry),
                GraphKind::DiffusionDecode => decode_graphs.push(entry),
                _ => unreachable!(),
            }
        }

        if encode_graphs.is_empty() {
            return Err("diffusion catalog lacks a diffusion_encode graph".into());
        }
        if supports_vision && vision_graphs.is_empty() {
            return Err("image-editing diffusion catalog lacks a vision graph".into());
        }
        let vision = if supports_vision {
            contract.vision.validate()?;
            contract.vision.clone()
        } else {
            VisionCapabilities::disabled()
        };
        for (res_idx, res) in resolutions.iter().enumerate() {
            if !denoise_graphs
                .iter()
                .any(|g| g.token_capacity as u64 == res.patch_tokens)
            {
                return Err(format!(
                    "declared resolution {}x{} lacks a diffusion_denoise graph for {} patch tokens",
                    res.width, res.height, res.patch_tokens
                )
                .into());
            }
            if !decode_graphs.iter().any(|g| g.profile == res_idx as u32) {
                return Err(format!(
                    "declared resolution {}x{} lacks a diffusion_decode graph",
                    res.width, res.height
                )
                .into());
            }
        }

        encode_graphs.sort_by_key(|g| (g.token_capacity, g.graph_index));
        denoise_graphs.sort_by_key(|g| (g.profile, g.batch_capacity, g.graph_index));
        decode_graphs.sort_by_key(|g| (g.profile, g.graph_index));
        vision_graphs.sort_by_key(|&(graph_index, cap)| (cap, graph_index));

        // Align state-row stride across all selected graphs so omni diffusion slots
        // never alias rows reserved for multi-row text execution in `state_pool`.
        let mut state_rows_per_request = 1usize;
        for graph in &manifest.graphs {
            let semantics = contract.graph(&graph.name)?;
            state_rows_per_request = state_rows_per_request.max(semantics.state_rows_per_request);
        }

        Ok(Self {
            max_active: manifest.max_active,
            state_rows,
            state_rows_per_request,
            resolutions,
            output_buffers,
            audio_outputs,
            image_variant_count,
            min_steps: bounds.min_steps,
            max_steps: bounds.max_steps,
            default_steps: bounds.default_steps,
            default_resolution,
            default_video_resolution,
            encode_graphs,
            denoise_graphs,
            decode_graphs,
            supports_vision,
            vision,
            vision_graphs,
        })
    }

    pub fn with_state_rows_per_request(mut self, rows: usize) -> Result<Self> {
        if rows == 0 {
            return Err("state_rows_per_request must be positive".into());
        }
        self.state_rows_per_request = rows;
        Ok(self)
    }

    pub fn with_max_active(mut self, max_active: usize) -> Result<Self> {
        if max_active == 0 || max_active > self.state_rows {
            return Err("diffusion max_active must be positive and within state_rows".into());
        }
        self.max_active = max_active;
        Ok(self)
    }

    /// Returns the 1-based base continuation row in `STATE_ROWS` for `slot`,
    /// preserving row `0` as the immutable null sentinel row.
    pub fn state_row_for_slot(&self, slot: usize) -> usize {
        1 + slot * self.state_rows_per_request
    }

    pub fn resolution(&self, resolution_index: usize) -> Option<DiffusionResolution> {
        self.resolutions.get(resolution_index).copied()
    }

    pub fn output_buffer(&self, resolution_index: usize) -> Option<&str> {
        self.output_buffers.get(resolution_index).map(String::as_str)
    }

    pub fn audio_output(
        &self,
        resolution_index: usize,
    ) -> Option<&crate::model::AudioOutputSpec> {
        self.audio_outputs.get(resolution_index).and_then(Option::as_ref)
    }

    pub fn has_video_variants(&self) -> bool {
        self.default_video_resolution.is_some()
    }

    pub fn max_prompt_tokens(&self) -> usize {
        self.encode_graphs
            .iter()
            .map(|g| g.token_capacity)
            .max()
            .unwrap_or(0)
    }

    pub fn encode_graph_for_prompt(&self, prompt_tokens: usize) -> Option<&DiffusionGraphEntry> {
        let required = prompt_tokens.max(1);
        self.encode_graphs
            .iter()
            .find(|g| g.token_capacity >= required)
    }

    pub fn denoise_graphs_for_profile(
        &self,
        patch_tokens: u32,
    ) -> impl Iterator<Item = &DiffusionGraphEntry> {
        self.denoise_graphs
            .iter()
            .filter(move |g| g.profile == patch_tokens)
    }

    pub fn denoise_graphs_for_resolution(
        &self,
        resolution_index: usize,
    ) -> impl Iterator<Item = &DiffusionGraphEntry> {
        let profile = self
            .resolutions
            .get(resolution_index)
            .map(|r| r.patch_tokens as u32);
        self.denoise_graphs
            .iter()
            .filter(move |g| profile.is_some_and(|p| g.profile == p))
    }

    pub fn decode_graph_for_resolution(
        &self,
        resolution_index: usize,
    ) -> Option<&DiffusionGraphEntry> {
        let profile = u32::try_from(resolution_index).ok()?;
        self.decode_graphs.iter().find(|g| g.profile == profile)
    }

    pub fn vision_graph_for_patches(&self, patches: usize) -> Option<(usize, usize)> {
        self.vision_graphs
            .iter()
            .copied()
            .find(|&(_, patch_capacity)| patch_capacity >= patches)
    }

    pub fn vision_entry(&self, graph_index: usize) -> Option<DiffusionGraphEntry> {
        let &(idx, patch_capacity) = self
            .vision_graphs
            .iter()
            .find(|&&(idx, _)| idx == graph_index)?;
        let profile = u32::try_from(patch_capacity).ok()?;
        Some(DiffusionGraphEntry {
            graph_index: idx,
            kind: GraphKind::Vision,
            profile,
            batch_capacity: 1,
            token_capacity: patch_capacity,
            output_width: 0,
            output_height: 0,
            has_output_bindings: false,
        })
    }

    pub fn graph(&self, graph_index: usize) -> Option<&DiffusionGraphEntry> {
        self.encode_graphs
            .iter()
            .chain(&self.denoise_graphs)
            .chain(&self.decode_graphs)
            .find(|g| g.graph_index == graph_index)
    }

    pub fn graph_entry(&self, graph_index: usize) -> Option<DiffusionGraphEntry> {
        self.graph(graph_index)
            .copied()
            .or_else(|| self.vision_entry(graph_index))
    }

    fn all_cost_keys(&self) -> impl Iterator<Item = DiffusionCostKey> + '_ {
        self.encode_graphs
            .iter()
            .chain(&self.denoise_graphs)
            .chain(&self.decode_graphs)
            .map(|g| g.cost_key())
            .chain(self.vision_graphs.iter().map(|&(_, cap)| DiffusionCostKey {
                kind: GraphKind::Vision,
                profile: cap as u32,
                batch: 1,
            }))
    }
}

/// Admission specification for one diffusion image generation request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffusionRequestSpec {
    pub resolution_index: usize,
    pub prompt_tokens: usize,
    pub total_steps: u32,
    pub vision_patches: Vec<usize>,
}

/// Execution stage of a live diffusion request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffusionPhase {
    Vision,
    Encode,
    Denoise,
    Decode,
}

/// One request lane participating in a scheduled diffusion graph launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionLane {
    pub handle: RequestHandle,
    pub slot: usize,
    pub generation: u64,
    pub state_row: usize,
    pub step_index: u32,
    pub total_steps: u32,
    pub resolution_index: usize,
}

/// Scheduled diffusion graph launch and its pipeline ordering flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffusionStep {
    pub graph_index: usize,
    pub kind: GraphKind,
    pub lanes: Vec<DiffusionLane>,
    pub requires_empty_queue: bool,
    pub blocks_following: bool,
    pub resolution_index: Option<usize>,
}

/// Immutable diffusion scheduling plan frozen at selection time for commit validation.
#[derive(Clone, Debug)]
pub struct DiffusionPlan {
    owner: Arc<()>,
    pub step: DiffusionStep,
    pub duration_ns: u64,
    pub rate: ValueRate,
    pub origin: TimingOrigin,
    selection_log_scale: f64,
    cost_key: DiffusionCostKey,
    plan_origin: refresh::PlanOrigin<DiffusionCostKey>,
    selected_at_ns: u64,
}

impl DiffusionPlan {
    pub fn value_rate(&self) -> ValueRate {
        self.rate
    }

    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }

    pub fn cost_key(&self) -> DiffusionCostKey {
        self.cost_key
    }

    pub fn selected_at_ns(&self) -> u64 {
        self.selected_at_ns
    }

    pub(super) fn is_probe(&self) -> bool {
        self.plan_origin.is_probe()
    }
}

/// Per-lane status produced when a committed diffusion submission completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionCompletionEvent {
    pub handle: RequestHandle,
    pub kind: GraphKind,
    pub completed_steps: u32,
    pub total_steps: u32,
    pub finished: bool,
    pub failed: bool,
    pub cancelled: bool,
}

pub(super) struct LiveDiffusionRequest {
    pub(super) handle: RequestHandle,
    pub(super) spec: DiffusionRequestSpec,
    encode_graph_index: usize,
    encode_cost_key: DiffusionCostKey,
    denoise_profile: u32,
    decode_graph_index: usize,
    decode_cost_key: DiffusionCostKey,
    pub(super) phase: DiffusionPhase,
    pub(super) completed_steps: u32,
    pub(super) scheduled_steps: u32,
    pub(super) last_use: Fence,
    pending: usize,
    pub(super) image_slot: Option<usize>,
    pub(super) vision_encoded: usize,
    vision_in_flight: bool,
    conditioned_inputs_ready: bool,
    encode_in_flight: bool,
    decode_in_flight: bool,
    arrival_ns: u64,
    last_progress_ns: u64,
    last_output_ns: Option<u64>,
    pub(super) pending_publication_fence: Option<Fence>,
    last_output_fence: Option<Fence>,
    published_deliveries: u64,
    pub(super) admission_order: u64,
    pub(super) service: service::ServiceAccounting,
}

impl LiveDiffusionRequest {
    fn remaining_denoise_steps(&self) -> u32 {
        match self.phase {
            DiffusionPhase::Vision | DiffusionPhase::Encode => self.spec.total_steps,
            DiffusionPhase::Denoise => self.spec.total_steps.saturating_sub(self.scheduled_steps),
            DiffusionPhase::Decode => 0,
        }
    }
}

pub(super) struct RetiringDiffusionSlot {
    pub(super) handle: RequestHandle,
    pub(super) through: Fence,
    pub(super) image_slot: Option<usize>,
    #[cfg(test)]
    pub(super) phase: DiffusionPhase,
    pub(super) total_steps: u32,
    pub(super) completed_steps: u32,
    #[cfg(test)]
    pub(super) scheduled_steps: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RgbBufOwner {
    pub(super) slot: usize,
    pub(super) generation: u64,
    pub(super) fence: Fence,
}

pub(super) struct DiffusionSubmission {
    pub(super) step: DiffusionStep,
    pub(super) cost_key: DiffusionCostKey,
    pub(super) plan_origin: refresh::PlanOrigin<DiffusionCostKey>,
    pub(super) solo_work_ms: Vec<(RequestHandle, f64)>,
}

/// Coalescing bonus kept relative to a per-profile log anchor so large fairness
/// prices cannot overflow `f64::exp()` before final `log_scale` normalization.
#[derive(Clone, Copy, Default)]
pub(super) struct CoalesceBonus {
    anchor: f64,
    scaled_value: f64,
}

impl CoalesceBonus {
    fn is_positive(self) -> bool {
        self.scaled_value > 0.0 && self.scaled_value.is_finite() && self.anchor.is_finite()
    }

    fn log_value(self) -> Option<f64> {
        self.is_positive()
            .then(|| self.anchor + self.scaled_value.ln())
    }

    fn at_scale(self, log_scale: f64) -> f64 {
        if self.is_positive() {
            self.scaled_value * (self.anchor - log_scale).exp()
        } else {
            0.0
        }
    }
}

struct Candidate {
    entry: DiffusionGraphEntry,
    lanes: Vec<DiffusionLane>,
    requires_empty_queue: bool,
    blocks_following: bool,
    resolution_index: Option<usize>,
    duration_ns: u64,
    rate: ValueRate,
    min_arrival_ns: u64,
    min_admission_order: u64,
}

/// Diffusion scheduling state owned by `RequestScheduler`.
pub(super) struct DiffusionState {
    pub(super) catalog: DiffusionCatalog,
    pub(super) policy: DiffusionPolicyConfig,
    pub(super) frame_owner: [Option<Fence>; 2],
    pub(super) rgb_buf_owner: Option<RgbBufOwner>,
    pub(super) costs: cost::FixedCostTable<DiffusionCostKey>,
}

impl DiffusionState {
    fn new(catalog: DiffusionCatalog, policy: DiffusionPolicyConfig) -> Result<Self> {
        policy.validate()?;
        if catalog.max_active == 0
            || catalog.max_active > catalog.state_rows
            || catalog.state_rows > REQUEST_LANES
            || catalog.state_rows_per_request == 0
        {
            return Err("invalid diffusion catalog slot capacity".into());
        }
        if catalog.resolutions.is_empty()
            || catalog.encode_graphs.is_empty()
            || catalog.denoise_graphs.is_empty()
            || catalog.decode_graphs.is_empty()
        {
            return Err("diffusion catalog requires encode, denoise, and decode graphs".into());
        }
        let costs = cost::FixedCostTable::new(catalog.all_cost_keys(), policy.estimate_ttl_ns)?;
        Ok(Self {
            catalog,
            policy,
            frame_owner: [None; 2],
            rgb_buf_owner: None,
            costs,
        })
    }
}

impl RequestScheduler {
    /// Constructs a diffusion-only `RequestScheduler` over `catalog` with zero paged KV storage.
    pub fn new_diffusion(catalog: DiffusionCatalog, policy: DiffusionPolicyConfig) -> Result<Self> {
        let state = DiffusionState::new(catalog, policy)?;
        let limits = SchedulerLimits {
            max_active: state.catalog.max_active,
            request_slots: state.catalog.state_rows,
            max_sequence_tokens: 0,
            prefill_chunk_size: 0,
            pages: 0,
            snapshots: 0,
        };
        let vision = state.catalog.vision.clone();
        let free_image_slots = (0..vision.feature_slots).collect();
        let capabilities = SchedulerCapabilities {
            page_tokens: 0,
            vocabulary: 0,
            completion_token_capacity: 1,
            state_rows_per_request: Some(state.catalog.state_rows_per_request),
            draft_pages_per_request: 0,
            vision,
            completion_inputs: Vec::new(),
            async_grammar_graphs: vec![],
            speculative_allocations: Vec::new(),
            core_parameters: Vec::new(),
        };
        let cache = PrefixCheckpointCache::new([0u8; 32], 0, 0, 1)?;
        let slot_count = state.catalog.state_rows;
        Ok(Self {
            plan_owner: Arc::new(()),
            limits,
            free_image_slots,
            free_audio_slots: BTreeSet::new(),
            capabilities,
            identity: [0u8; 32],
            cache,
            slots: (0..slot_count).map(|_| Slot::new()).collect(),
            text_enabled: false,
            diffusion: Some(state),
            free_pages: BTreeSet::new(),
            device_pages: 0,
            free_device_pages: 0,
            shared_host_kv: false,
            free_snapshots: BTreeSet::new(),
            snapshot_pages: Vec::new(),
            page_snapshot_refs: Vec::new(),
            freeable_prefix_scratch: std::cell::RefCell::new(Vec::new()),
            projection_scratch: std::cell::RefCell::new(cache_memory::ProjectionScratch::default()),
            rounds_scratch: std::cell::RefCell::new(rounds::RoundsScratch::default()),
            visited_checkpoints_scratch: std::cell::RefCell::new(std::collections::HashSet::new()),
            prefix_topology_epoch: 0,
            cached_shared_pages: std::cell::Cell::new((u64::MAX, 0)),
            retired: Vec::new(),
            submissions: BTreeMap::new(),
            completed: Fence(0),
            submitted: Fence(0),
            now_ns: 0,
            policy: PolicyConfig::default(),
            candidates: policy::scratch(),
            checkpoint_selections: Default::default(),
            stats: SchedulerStats::default(),
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_catalog: Default::default(),
            prefill_catalog: Vec::new(),
            terminal_prefill_catalog: Vec::new(),
            terminal_prefill_window: 0,
            scored_prefill_catalog: Vec::new(),
            packed_prefill_catalog: Vec::new(),
            mixed_catalog: Vec::new(),
            mixed_prefill_catalog: Vec::new(),
            forecasts: rounds::Forecasts::new(1),
            costs: cost::ActionCosts::default(),
            snapshot_discovery: None,
            refresh: refresh::RefreshState::default(),
            tickets: HashMap::new(),
            track_publications: false,
            publications: Vec::new(),
            offered_publications: BTreeSet::new(),
            pending_reoffers: BTreeSet::new(),
            reused: Vec::new(),
            track_evictions: false,
            evictions: Vec::new(),
            evictions_lost: false,
            compacted_ancestors: HashMap::new(),
            pinned_eviction_pressure: false,
            admissions: 0,
            ttft_interleave: 0,
            ttft_owe_oldest: false,
        })
    }

    /// Enables iterative diffusion scheduling alongside autoregressive text scheduling
    /// on the same physical slot pool, submission timeline, and GPU-time service currency.
    pub fn with_diffusion(
        mut self,
        catalog: DiffusionCatalog,
        policy: DiffusionPolicyConfig,
    ) -> Result<Self> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("diffusion scheduling must be configured before admission".into());
        }
        if self.diffusion.is_some() {
            return Err("diffusion scheduling is already configured".into());
        }
        let state = DiffusionState::new(catalog, policy)?;
        if state.catalog.max_active != self.limits.max_active
            || state.catalog.state_rows < self.limits.request_capacity()
            || state.catalog.state_rows_per_request != self.execution_rows()
        {
            return Err(
                "diffusion catalog capacity and state-row stride must match the scheduler".into(),
            );
        }
        self.diffusion = Some(state);
        Ok(self)
    }

    pub fn diffusion_catalog(&self) -> Option<&DiffusionCatalog> {
        self.diffusion.as_ref().map(|d| &d.catalog)
    }

    pub fn diffusion_policy(&self) -> Option<DiffusionPolicyConfig> {
        self.diffusion.as_ref().map(|d| d.policy)
    }

    fn diffusion_state(&self) -> Result<&DiffusionState> {
        self.diffusion
            .as_ref()
            .ok_or_else(|| "diffusion scheduling is not enabled on this scheduler".into())
    }

    pub fn admit_diffusion(&mut self, spec: DiffusionRequestSpec) -> Result<RequestHandle> {
        let has_vision = !spec.vision_patches.is_empty();
        let (encode_graph_index, encode_cost_key, denoise_profile, decode_graph_index, decode_cost_key) = {
            let diff = self.diffusion_state()?;
            let resolution = diff
                .catalog
                .resolution(spec.resolution_index)
                .ok_or_else(|| {
                    crate::Error::admission(
                        crate::AdmissionError::Invalid,
                        "unknown diffusion resolution index",
                    )
                })?;
            if spec.total_steps == 0
                || spec.total_steps < diff.catalog.min_steps
                || spec.total_steps > diff.catalog.max_steps
            {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Invalid,
                    "diffusion request step count outside contract bounds",
                ));
            }
            let encode_graph = diff
                .catalog
                .encode_graph_for_prompt(spec.prompt_tokens)
                .ok_or_else(|| {
                    crate::Error::admission(
                        crate::AdmissionError::Invalid,
                        "diffusion prompt length exceeds prepared encode capacity",
                    )
                })?;
            let decode_graph = diff
                .catalog
                .decode_graph_for_resolution(spec.resolution_index)
                .ok_or_else(|| {
                    crate::Error::admission(
                        crate::AdmissionError::Invalid,
                        "diffusion resolution lacks a decode graph",
                    )
                })?;
            if has_vision {
                if !diff.catalog.supports_vision || !self.capabilities.vision.enabled() {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Feature,
                        "vision-conditioned diffusion is not supported by this model core",
                    ));
                }
                let merge = self.capabilities.vision.patches_per_feature;
                let max_features = self.capabilities.vision.features_per_request;
                let mut total_features = 0usize;
                for &patches in &spec.vision_patches {
                    if patches == 0
                        || merge == 0
                        || !patches.is_multiple_of(merge)
                        || diff.catalog.vision_graph_for_patches(patches).is_none()
                    {
                        return Err(crate::Error::admission(
                            crate::AdmissionError::Invalid,
                            "diffusion image patch count exceeds prepared vision graph capacity",
                        ));
                    }
                    total_features = total_features
                        .checked_add(patches / merge)
                        .filter(|&total| total <= max_features)
                        .ok_or_else(|| {
                            crate::Error::admission(
                                crate::AdmissionError::Invalid,
                                "diffusion images exceed prepared vision feature storage",
                            )
                        })?;
                }
            }
            if self.active_request_count() >= self.limits.max_active {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "diffusion scheduler active request limit reached",
                ));
            }
            (
                encode_graph.graph_index,
                encode_graph.cost_key(),
                resolution.patch_tokens as u32,
                decode_graph.graph_index,
                decode_graph.cost_key(),
            )
        };
        let slot_index = self.free_slot()?;
        let next_generation = self.slots[slot_index]
            .generation
            .checked_add(1)
            .filter(|generation| *generation <= i64::MAX as u64)
            .ok_or("diffusion request generation overflow")?;
        let image_slot = if has_vision {
            Some(self.free_image_slots.pop_first().ok_or_else(|| {
                crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "image feature slots are occupied or awaiting GPU retirement",
                )
            })?)
        } else {
            None
        };

        let slot = &mut self.slots[slot_index];
        debug_assert!(!slot.is_occupied());
        slot.generation = next_generation;
        let handle = RequestHandle {
            slot: slot_index as u32,
            generation: slot.generation,
        };
        let admission_order = self.admissions;
        self.admissions += 1;

        let mut service = service::ServiceAccounting::default();
        service.tokens = Some(ServicePrice::initial(1.0));

        let now_ns = self.now_ns;
        slot.diffusion = Some(LiveDiffusionRequest {
            handle,
            spec,
            encode_graph_index,
            encode_cost_key,
            denoise_profile,
            decode_graph_index,
            decode_cost_key,
            phase: if has_vision {
                DiffusionPhase::Vision
            } else {
                DiffusionPhase::Encode
            },
            completed_steps: 0,
            scheduled_steps: 0,
            last_use: Fence(0),
            pending: 0,
            image_slot,
            vision_encoded: 0,
            vision_in_flight: false,
            conditioned_inputs_ready: !has_vision,
            encode_in_flight: false,
            decode_in_flight: false,
            arrival_ns: now_ns,
            last_progress_ns: now_ns,
            last_output_ns: None,
            pending_publication_fence: None,
            last_output_fence: None,
            published_deliveries: 0,
            admission_order,
            service,
        });
        Ok(handle)
    }

    pub fn diffusion_conditioned_inputs_ready(
        &mut self,
        handle: RequestHandle,
        ready: bool,
    ) -> Result<()> {
        let _ = self.live_diffusion_request(handle)?;
        self.slots[handle.slot as usize]
            .diffusion
            .as_mut()
            .unwrap()
            .conditioned_inputs_ready = ready;
        Ok(())
    }

    pub fn diffusion_image_slot(&self, handle: RequestHandle) -> Result<Option<usize>> {
        Ok(self.live_diffusion_request(handle)?.image_slot)
    }

    pub fn is_diffusion_submission(&self, fence: Fence) -> bool {
        self.submissions
            .get(&fence)
            .is_some_and(Submission::is_diffusion)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn diffusion_awaits_vision(&self, handle: RequestHandle) -> bool {
        self.live_diffusion_request(handle).is_ok_and(|req| {
            req.phase == DiffusionPhase::Vision
                && !req.vision_in_flight
                && !req.conditioned_inputs_ready
        })
    }

    /// Records publication of a client-visible per-step diffusion output (progress or
    /// partial image) produced by `fence`, crediting delivery service price and
    /// resetting inter-step waiting age.
    pub fn published_diffusion_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()> {
        let _ = self.diffusion_state()?;
        let adaptation_ms = self.service_adaptation_ms();
        if fence != self.completed {
            return Err("output publication must be reported before the next completion".into());
        }
        if self.live_diffusion_request(handle)?.pending_publication_fence != Some(fence) {
            return Err(
                "output publication must name the request's latest denoise step completion".into(),
            );
        }
        let now_ns = self.now_ns;
        let req = self.slots[handle.slot as usize].diffusion.as_mut().unwrap();
        if req.last_output_fence != Some(fence) {
            req.published_deliveries += 1;
            req.last_output_fence = Some(fence);
            req.service.publish(fence, adaptation_ms);
        }
        req.last_output_ns = Some(now_ns);
        Ok(())
    }

    pub(super) fn live_diffusion_slots(&self) -> Vec<usize> {
        let Some(diff) = self.diffusion.as_ref() else {
            return Vec::new();
        };
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let req = slot.diffusion.as_ref()?;
                if diff.rgb_buf_owner.is_some_and(|o| o.slot == idx) {
                    return None;
                }
                Some(idx).filter(|_| {
                    !matches!(
                        (
                            req.phase,
                            req.vision_in_flight,
                            req.conditioned_inputs_ready,
                            req.encode_in_flight,
                            req.decode_in_flight,
                        ),
                        (DiffusionPhase::Vision, true, _, _, _)
                            | (DiffusionPhase::Vision, _, false, _, _)
                            | (DiffusionPhase::Encode, _, _, true, _)
                            | (DiffusionPhase::Decode, _, _, _, true)
                    )
                })
            })
            .collect()
    }

    pub(super) fn plan_diffusion_at(&self, now_ns: u64) -> Option<DiffusionPlan> {
        let diff = self.diffusion.as_ref()?;
        let effective_now = self.now_ns.max(now_ns);
        if self.submissions.len() >= 2 {
            return None;
        }
        if self.submissions.values().any(|sub| sub.blocks_following) {
            return None;
        }
        if self.submissions.values().any(|sub| !sub.is_diffusion()) {
            return None;
        }
        let next_fence = self.submitted.0.checked_add(1)?;
        if diff.frame_owner[(next_fence as usize) % 2].is_some() {
            return None;
        }

        let live_slots = self.live_diffusion_slots();
        if live_slots.is_empty() {
            return None;
        }

        let window_ns = self
            .submissions
            .values()
            .map(|sub| sub.expected_finish_ns)
            .max()
            .unwrap_or(effective_now)
            .saturating_sub(effective_now);
        let (values, total_age_price, log_scale, bonuses) =
            self.compute_diffusion_lane_values(&live_slots, effective_now, window_ns);
        self.select_diffusion_plan_with_values(
            &live_slots,
            &values,
            total_age_price,
            log_scale,
            &bonuses,
            effective_now,
            self.submissions.is_empty(),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_diffusion_plan_with_values(
        &self,
        live_slots: &[usize],
        values: &[LaneValue; REQUEST_LANES],
        total_age_price: f64,
        log_scale: f64,
        bonuses: &[CoalesceBonus; REQUEST_LANES],
        effective_now: u64,
        allow_empty_queue_candidates: bool,
        defer_queue_check: bool,
    ) -> Option<DiffusionPlan> {
        let diff = self.diffusion.as_ref()?;
        let queue_empty = self.submissions.is_empty();
        // Trailing-barrier chaining on step N - 1 is permitted in frame 1 only behind
        // a non-barrier DiffusionDenoise submission (or when competing for next empty-queue slot).
        let allow_barrier = allow_empty_queue_candidates
            || self.submissions.values().all(|sub| {
                sub.as_diffusion().is_some_and(|d| {
                    d.step.kind == GraphKind::DiffusionDenoise && !d.step.blocks_following
                })
            });
        let allow_encode = allow_empty_queue_candidates;
        let allow_decode =
            allow_empty_queue_candidates && diff.rgb_buf_owner.is_none() && allow_barrier;

        let mut decode_candidates = Vec::new();
        if allow_decode {
            for &slot in live_slots {
                let req = self.slots[slot].diffusion.as_ref().unwrap();
                if req.phase != DiffusionPhase::Decode {
                    continue;
                }
                let entry = *diff
                    .catalog
                    .graph(req.decode_graph_index)
                    .expect("validated decode graph");
                let duration_ns = diff.costs.duration(entry.cost_key()).unwrap_or(0);
                let duration_ms = duration_ns as f64 / 1e6;
                let value = values[slot].finish(duration_ms, duration_ms);
                let rate = ValueRate::new(duration_ns, value, total_age_price);
                decode_candidates.push(Candidate {
                    entry,
                    lanes: vec![self.make_diffusion_lane(req, 0)],
                    requires_empty_queue: true,
                    blocks_following: true,
                    resolution_index: Some(req.spec.resolution_index),
                    duration_ns,
                    rate,
                    min_arrival_ns: req.arrival_ns,
                    min_admission_order: req.admission_order,
                });
            }
        }

        if diff.policy.terminal_decode_priority && !decode_candidates.is_empty() {
            let best = Self::select_best_diffusion(decode_candidates)?;
            return Some(self.build_diffusion_plan(best, log_scale, effective_now, false));
        }

        let mut candidates = decode_candidates;

        if allow_encode {
            for &slot in live_slots {
                let req = self.slots[slot].diffusion.as_ref().unwrap();
                if req.phase == DiffusionPhase::Vision {
                    let patches = req.spec.vision_patches[req.vision_encoded];
                    let (graph_index, _) = diff
                        .catalog
                        .vision_graph_for_patches(patches)
                        .expect("validated vision graph");
                    let entry = diff
                        .catalog
                        .vision_entry(graph_index)
                        .expect("validated vision entry");
                    let duration_ns = diff.costs.duration(entry.cost_key()).unwrap_or(0);
                    let vision_ms = self.effective_vision_step_ms(req, patches);
                    let vision_value = values[slot].output_token * vision_ms
                        + values[slot].first_output_value;
                    let rate = ValueRate::new(duration_ns, vision_value, total_age_price);
                    candidates.push(Candidate {
                        entry,
                        lanes: vec![self.make_diffusion_lane(req, req.vision_encoded as u32)],
                        requires_empty_queue: true,
                        blocks_following: true,
                        resolution_index: None,
                        duration_ns,
                        rate,
                        min_arrival_ns: req.arrival_ns,
                        min_admission_order: req.admission_order,
                    });
                    continue;
                }
                if req.phase != DiffusionPhase::Encode {
                    continue;
                }
                let entry = *diff
                    .catalog
                    .graph(req.encode_graph_index)
                    .expect("validated encode graph");
                let duration_ns = diff.costs.duration(entry.cost_key()).unwrap_or(0);
                let (enc_ms, _, _) = self.effective_solo_durations_ms(req);
                let encode_value = values[slot].output_token * enc_ms
                    + values[slot].first_output_value
                    + bonuses[slot].at_scale(log_scale);
                let mut rate = ValueRate::new(duration_ns, encode_value, total_age_price);
                if duration_ns > 0 && diff.policy.two_stage_lookahead {
                    if let Some(lookahead) = self.two_stage_encode_rate(
                        slot,
                        duration_ns,
                        encode_value,
                        live_slots,
                        values,
                        total_age_price,
                    ) && lookahead > rate.score
                    {
                        rate.score = lookahead;
                    }
                }
                candidates.push(Candidate {
                    entry,
                    lanes: vec![self.make_diffusion_lane(req, 0)],
                    requires_empty_queue: true,
                    blocks_following: true,
                    resolution_index: None,
                    duration_ns,
                    rate,
                    min_arrival_ns: req.arrival_ns,
                    min_admission_order: req.admission_order,
                });
            }
        }

        // Group ready denoisers by denoise patch-token profile.
        let mut profiles: Vec<u32> = Vec::new();
        for &slot in live_slots {
            let req = self.slots[slot].diffusion.as_ref().unwrap();
            if req.phase == DiffusionPhase::Denoise && req.remaining_denoise_steps() > 0 {
                if !profiles.contains(&req.denoise_profile) {
                    profiles.push(req.denoise_profile);
                }
            }
        }
        profiles.sort_unstable();

        for profile in profiles {
            let mut ready_all: Vec<usize> = Vec::new();
            let mut ready_non_final: Vec<usize> = Vec::new();
            for &slot in live_slots {
                let req = self.slots[slot].diffusion.as_ref().unwrap();
                if req.phase != DiffusionPhase::Denoise
                    || req.denoise_profile != profile
                    || req.remaining_denoise_steps() == 0
                {
                    continue;
                }
                ready_all.push(slot);
                if req.remaining_denoise_steps() > 1 {
                    ready_non_final.push(slot);
                }
            }
            let pool = if allow_barrier {
                &ready_all
            } else {
                &ready_non_final
            };
            if pool.is_empty() {
                continue;
            }
            let profile_graphs: Vec<DiffusionGraphEntry> =
                diff.catalog.denoise_graphs_for_profile(profile).copied().collect();
            for &entry in &profile_graphs {
                let cost_key = entry.cost_key();
                let duration_ns = diff.costs.duration(cost_key).unwrap_or(0);
                let requires_empty_queue = entry.has_output_bindings
                    || duration_ns == 0
                    || !diff.costs.is_fresh_at(cost_key, effective_now);
                if requires_empty_queue && !allow_empty_queue_candidates {
                    continue;
                }
                let max_b = pool.len().min(entry.batch_capacity);
                if max_b == 0 {
                    continue;
                }
                let duration_ms = duration_ns as f64 / 1e6;
                let offers: Vec<(usize, f64)> = pool
                    .iter()
                    .map(|&slot| {
                        let req = self.slots[slot].diffusion.as_ref().unwrap();
                        let (_, den1_ms, _) = self.effective_solo_durations_ms(req);
                        (slot, values[slot].decode_within(den1_ms, 0.0, duration_ms))
                    })
                    .collect();
                if duration_ns == 0 {
                    // Avoid discovering a wider unmeasured graph on padded cohorts when a
                    // strictly smaller prepared batch capacity already fits the cohort.
                    let smaller_fits = profile_graphs.iter().any(|other| {
                        other.batch_capacity >= max_b && other.batch_capacity < entry.batch_capacity
                    });
                    if smaller_fits {
                        continue;
                    }
                    let mask = best_cohort::<REQUEST_LANES>(&offers, max_b);
                    if let Some(candidate) = self.build_denoise_candidate(
                        entry,
                        mask,
                        &offers,
                        duration_ns,
                        total_age_price,
                        allow_barrier,
                        requires_empty_queue,
                    ) {
                        candidates.push(candidate);
                    }
                } else {
                    for b in 1..=max_b {
                        let mask = best_cohort::<REQUEST_LANES>(&offers, b);
                        if let Some(candidate) = self.build_denoise_candidate(
                            entry,
                            mask,
                            &offers,
                            duration_ns,
                            total_age_price,
                            allow_barrier,
                            requires_empty_queue,
                        ) {
                            candidates.push(candidate);
                        }
                    }
                }
            }
        }

        if candidates.is_empty() {
            return None;
        }

        // Check if a funded cost-refresh probe should replace an ordinary selection on an
        // empty queue so the probe completes over an isolated measured interval.
        if (queue_empty || defer_queue_check) && self.refresh.ready() {
            let best_idx = Self::best_diffusion_candidate_index(&candidates)?;
            if candidates[best_idx].duration_ns > 0 {
                let ordinary_key = candidates[best_idx].entry.cost_key();
                if let Some(probe_idx) = self.select_diffusion_refresh_candidate(
                    &candidates,
                    ordinary_key,
                    effective_now,
                ) {
                    let probe = candidates.swap_remove(probe_idx);
                    return Some(self.build_diffusion_plan(probe, log_scale, effective_now, true));
                }
            }
            let best = candidates.swap_remove(best_idx);
            return Some(self.build_diffusion_plan(best, log_scale, effective_now, false));
        }

        let best = Self::select_best_diffusion(candidates)?;
        Some(self.build_diffusion_plan(best, log_scale, effective_now, false))
    }

    pub fn commit_diffusion(&mut self, plan: &DiffusionPlan, fence: Fence) -> Result<()> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("diffusion execution plan belongs to another scheduler".into());
        }
        if fence <= self.submitted || fence.0 > i64::MAX as u64 {
            return Err("submission fences must increase within int64 range".into());
        }
        if self.submissions.len() >= 2 {
            return Err("submission window is full".into());
        }
        let parity = (fence.0 as usize) % 2;
        if self.submissions.values().any(|sub| sub.blocks_following) {
            return Err("submission queue is blocked by a trailing barrier".into());
        }
        if plan.step.lanes.is_empty() {
            return Err("diffusion step requires at least one lane".into());
        }

        let (entry, state_rows_per_request, rgb_busy, cost_fresh) = {
            let diff = self.diffusion_state()?;
            if diff.frame_owner[parity].is_some() {
                return Err("submission frame parity is still owned".into());
            }
            let entry = diff
                .catalog
                .graph_entry(plan.step.graph_index)
                .ok_or("unknown diffusion graph index")?;
            if entry.kind != plan.step.kind || entry.cost_key() != plan.cost_key {
                return Err("diffusion plan graph metadata mismatch".into());
            }
            if plan.step.lanes.len() > entry.batch_capacity {
                return Err("diffusion plan exceeds graph batch capacity".into());
            }
            if let refresh::PlanOrigin::RefreshStart(target) = plan.plan_origin {
                if diff.costs.duration(target).is_none_or(|d| d == 0)
                    || diff.costs.is_fresh_at(target, plan.selected_at_ns)
                {
                    return Err("refresh target must have a stale measured cost".into());
                }
                if target != plan.cost_key {
                    return Err("refresh must execute its physical target".into());
                }
            }
            (
                entry,
                diff.catalog.state_rows_per_request,
                diff.rgb_buf_owner.is_some(),
                diff.costs.is_fresh_at(plan.cost_key, plan.selected_at_ns),
            )
        };
        self.refresh.validate(plan.plan_origin)?;

        let mut seen_slots = 0u64;
        for lane in &plan.step.lanes {
            if lane.slot >= self.slots.len()
                || lane.state_row != 1 + lane.slot * state_rows_per_request
            {
                return Err("diffusion lane slot out of bounds".into());
            }
            let bit = 1u64 << lane.slot;
            if seen_slots & bit != 0 {
                return Err("diffusion plan contains duplicate slots".into());
            }
            seen_slots |= bit;
            if lane.handle.slot as usize != lane.slot || lane.handle.generation != lane.generation {
                return Err("diffusion lane handle mismatch".into());
            }
        }

        let queue_empty = self.submissions.is_empty();
        if (plan.step.requires_empty_queue || plan.plan_origin.is_probe()) && !queue_empty {
            return Err("exclusive diffusion step requires an empty queue".into());
        }

        match plan.step.kind {
            GraphKind::Vision => {
                if !queue_empty
                    || plan.step.lanes.len() != 1
                    || !plan.step.requires_empty_queue
                    || !plan.step.blocks_following
                {
                    return Err("diffusion vision requires an empty queue and single lane".into());
                }
                let lane = plan.step.lanes[0];
                let req = self.live_diffusion_request(lane.handle)?;
                if req.phase != DiffusionPhase::Vision
                    || req.vision_in_flight
                    || !req.conditioned_inputs_ready
                    || req.pending != 0
                    || req.vision_encoded >= req.spec.vision_patches.len()
                    || lane.step_index != req.vision_encoded as u32
                    || lane.total_steps != req.spec.total_steps
                    || lane.resolution_index != req.spec.resolution_index
                    || req.image_slot.is_none()
                {
                    return Err("diffusion vision lane state does not match plan".into());
                }
                let patches = req.spec.vision_patches[req.vision_encoded];
                let expected = self
                    .diffusion
                    .as_ref()
                    .and_then(|diff| diff.catalog.vision_graph_for_patches(patches))
                    .map(|(graph_index, _)| graph_index);
                if expected != Some(plan.step.graph_index) {
                    return Err("diffusion vision graph does not match next image patches".into());
                }
            }
            GraphKind::DiffusionEncode => {
                if !queue_empty
                    || plan.step.lanes.len() != 1
                    || !plan.step.requires_empty_queue
                    || !plan.step.blocks_following
                {
                    return Err("diffusion_encode requires an empty queue and single lane".into());
                }
                let lane = plan.step.lanes[0];
                let req = self.live_diffusion_request(lane.handle)?;
                if req.phase != DiffusionPhase::Encode
                    || req.encode_in_flight
                    || req.pending != 0
                    || lane.step_index != 0
                    || lane.total_steps != req.spec.total_steps
                    || lane.resolution_index != req.spec.resolution_index
                    || req.encode_graph_index != plan.step.graph_index
                {
                    return Err("diffusion_encode lane state does not match plan".into());
                }
            }
            GraphKind::DiffusionDenoise => {
                let mut reaches_final = false;
                for lane in &plan.step.lanes {
                    let req = self.live_diffusion_request(lane.handle)?;
                    if req.phase != DiffusionPhase::Denoise
                        || req.scheduled_steps >= req.spec.total_steps
                        || lane.step_index != req.scheduled_steps
                        || lane.total_steps != req.spec.total_steps
                        || lane.resolution_index != req.spec.resolution_index
                        || req.denoise_profile != entry.profile
                    {
                        return Err("diffusion_denoise lane state does not match plan".into());
                    }
                    if lane.step_index + 1 == lane.total_steps {
                        reaches_final = true;
                    }
                }
                let needs_exclusive = entry.has_output_bindings
                    || plan.plan_origin == refresh::PlanOrigin::Discovery
                    || plan.plan_origin.is_probe()
                    || !cost_fresh;
                if needs_exclusive && (!plan.step.requires_empty_queue || !queue_empty) {
                    return Err(
                        "exclusive diffusion_denoise step requires an empty queue".into(),
                    );
                }
                let expected_blocks = reaches_final || needs_exclusive;
                if plan.step.blocks_following != expected_blocks {
                    return Err("diffusion_denoise barrier flag does not match lane steps".into());
                }
                if !queue_empty
                    && !self.submissions.values().all(|sub| {
                        sub.as_diffusion().is_some_and(|d| {
                            d.step.kind == GraphKind::DiffusionDenoise && !d.step.blocks_following
                        })
                    })
                {
                    return Err(
                        "diffusion_denoise may pipeline only behind non-barrier diffusion_denoise"
                            .into(),
                    );
                }
            }
            GraphKind::DiffusionDecode => {
                if !queue_empty
                    || rgb_busy
                    || plan.step.lanes.len() != 1
                    || !plan.step.requires_empty_queue
                    || !plan.step.blocks_following
                {
                    return Err(
                        "diffusion_decode requires an empty queue and free RGB buffer".into(),
                    );
                }
                let lane = plan.step.lanes[0];
                let req = self.live_diffusion_request(lane.handle)?;
                if req.phase != DiffusionPhase::Decode
                    || req.decode_in_flight
                    || req.pending != 0
                    || req.completed_steps != req.spec.total_steps
                    || req.scheduled_steps != req.spec.total_steps
                    || lane.step_index != 0
                    || lane.total_steps != req.spec.total_steps
                    || lane.resolution_index != req.spec.resolution_index
                    || req.decode_graph_index != plan.step.graph_index
                {
                    return Err("diffusion_decode lane state does not match plan".into());
                }
            }
            _ => return Err("unsupported graph kind for diffusion scheduler".into()),
        }

        // Validation succeeded; commit state atomically across the unified scheduler.
        let participants = self.service_participants();

        let mut solo_work_ms = Vec::with_capacity(plan.step.lanes.len());
        for lane in &plan.step.lanes {
            let req = self.slots[lane.slot].diffusion.as_ref().unwrap();
            let work = self.measured_stage_solo_ms(req, plan.step.kind);
            solo_work_ms.push((lane.handle, work));
        }

        let start_ns = self
            .submissions
            .values()
            .map(|sub| sub.expected_finish_ns)
            .max()
            .unwrap_or(self.now_ns)
            .max(self.now_ns);
        let expected_finish_ns = start_ns.saturating_add(plan.duration_ns);

        self.submitted = fence;
        self.diffusion.as_mut().unwrap().frame_owner[parity] = Some(fence);
        for lane in &plan.step.lanes {
            let req = self.slots[lane.slot].diffusion.as_mut().unwrap();
            req.last_use = fence;
            req.pending += 1;
            match plan.step.kind {
                GraphKind::Vision => req.vision_in_flight = true,
                GraphKind::DiffusionEncode => req.encode_in_flight = true,
                GraphKind::DiffusionDenoise => req.scheduled_steps += 1,
                GraphKind::DiffusionDecode => {
                    req.decode_in_flight = true;
                    self.diffusion.as_mut().unwrap().rgb_buf_owner = Some(RgbBufOwner {
                        slot: lane.slot,
                        generation: lane.generation,
                        fence,
                    });
                }
                _ => unreachable!(),
            }
        }
        if let refresh::PlanOrigin::RefreshStart(target) = plan.plan_origin {
            self.diffusion.as_mut().unwrap().costs.record_attempt(target);
        }
        self.refresh.commit_origin(plan.plan_origin);
        self.submissions.insert(
            fence,
            Submission {
                payload: SubmissionPayload::Diffusion(DiffusionSubmission {
                    step: plan.step.clone(),
                    cost_key: plan.cost_key,
                    plan_origin: plan.plan_origin,
                    solo_work_ms,
                }),
                expected_finish_ns,
                estimated_duration_ns: plan.duration_ns,
                blocks_following: plan.step.blocks_following,
                participants,
            },
        );
        Ok(())
    }

    pub fn complete_diffusion(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: ExecutionTiming,
    ) -> Result<Vec<DiffusionCompletionEvent>> {
        let state_rows = self.diffusion_state()?.catalog.state_rows;
        if records.len() != state_rows {
            return Err("completion record count does not match state_rows".into());
        }
        if self.submissions.first_key_value().map(|(next, _)| *next) != Some(fence) {
            return Err("completion fence must match the oldest submitted step".into());
        }
        let submission = self
            .submissions
            .get(&fence)
            .and_then(Submission::as_diffusion)
            .ok_or("completion fence belongs to a text submission")?;
        self.refresh
            .validate_completion(submission.plan_origin, timing)?;

        if records.iter().enumerate().any(|(slot, record)| {
            record.status != 0 && !submission.step.lanes.iter().any(|lane| lane.slot == slot)
        }) {
            return Err(
                "completion contains an active physical slot outside the submitted lanes".into(),
            );
        }
        for lane in &submission.step.lanes {
            let record = &records[lane.slot];
            if !(1..=3).contains(&record.status)
                || record.generation != lane.generation as i64
                || record.submission_sequence != fence.0 as i64
            {
                return Err("completion record identity or status is invalid".into());
            }
        }

        // Validation passed; apply completion state atomically.
        for req in self.slots.iter_mut().filter_map(|s| s.diffusion.as_mut()) {
            req.pending_publication_fence = None;
            req.service.clear_pending_delivery();
        }
        let removed = self.submissions.remove(&fence).unwrap();
        let participants = removed.participants;
        let SubmissionPayload::Diffusion(submission) = removed.payload else {
            unreachable!("validated diffusion submission");
        };
        {
            let diff = self.diffusion.as_mut().unwrap();
            diff.frame_owner[(fence.0 as usize) % 2] = None;
            if submission.step.kind == GraphKind::DiffusionDecode {
                diff.rgb_buf_owner = None;
            }
            diff.costs.observe(submission.cost_key, timing);
        }
        self.refresh.complete(submission.plan_origin, timing);

        let now_ns = self.now_ns;
        let mut events = Vec::with_capacity(submission.step.lanes.len());
        let mut freed_image_slots = Vec::new();
        for lane in &submission.step.lanes {
            let record = &records[lane.slot];
            let failed = record.status == 3;
            let slot = &mut self.slots[lane.slot];
            if slot
                .diffusion
                .as_ref()
                .is_some_and(|req| req.handle == lane.handle)
            {
                let req = slot.diffusion.as_mut().unwrap();
                req.pending = req.pending.saturating_sub(1);
                match submission.step.kind {
                    GraphKind::Vision => {
                        req.vision_in_flight = false;
                        if failed {
                            let mut req = slot.diffusion.take().unwrap();
                            let image_slot = req.image_slot.take();
                            if req.last_use > fence {
                                slot.retiring_diffusion = Some(RetiringDiffusionSlot {
                                    handle: req.handle,
                                    through: req.last_use,
                                    image_slot,
                                    #[cfg(test)]
                                    phase: req.phase,
                                    total_steps: req.spec.total_steps,
                                    completed_steps: req.completed_steps,
                                    #[cfg(test)]
                                    scheduled_steps: req.scheduled_steps,
                                });
                            } else if let Some(img_slot) = image_slot {
                                freed_image_slots.push(img_slot);
                            }
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps: 0,
                                total_steps: lane.total_steps,
                                finished: true,
                                failed: true,
                                cancelled: false,
                            });
                        } else {
                            req.vision_encoded += 1;
                            req.last_progress_ns = now_ns;
                            if req.vision_encoded >= req.spec.vision_patches.len() {
                                req.phase = DiffusionPhase::Encode;
                            }
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps: 0,
                                total_steps: lane.total_steps,
                                finished: false,
                                failed: false,
                                cancelled: false,
                            });
                        }
                    }
                    GraphKind::DiffusionEncode => {
                        req.encode_in_flight = false;
                        if failed {
                            let mut req = slot.diffusion.take().unwrap();
                            let image_slot = req.image_slot.take();
                            if req.last_use > fence {
                                slot.retiring_diffusion = Some(RetiringDiffusionSlot {
                                    handle: req.handle,
                                    through: req.last_use,
                                    image_slot,
                                    #[cfg(test)]
                                    phase: req.phase,
                                    total_steps: req.spec.total_steps,
                                    completed_steps: req.completed_steps,
                                    #[cfg(test)]
                                    scheduled_steps: req.scheduled_steps,
                                });
                            } else if let Some(img_slot) = image_slot {
                                freed_image_slots.push(img_slot);
                            }
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps: 0,
                                total_steps: lane.total_steps,
                                finished: true,
                                failed: true,
                                cancelled: false,
                            });
                        } else {
                            // DiffusionDenoise reads only diffusion_state_pool, so the
                            // vision feature slot can return to the shared pool now.
                            if let Some(img_slot) = req.image_slot.take() {
                                freed_image_slots.push(img_slot);
                            }
                            req.phase = DiffusionPhase::Denoise;
                            req.last_progress_ns = now_ns;
                            req.service
                                .deliveries
                                .get_or_insert_with(|| ServicePrice::initial(1.0));
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps: 0,
                                total_steps: lane.total_steps,
                                finished: false,
                                failed: false,
                                cancelled: false,
                            });
                        }
                    }
                    GraphKind::DiffusionDenoise => {
                        if failed {
                            let mut req = slot.diffusion.take().unwrap();
                            let image_slot = req.image_slot.take();
                            let completed_steps = req.completed_steps;
                            if req.last_use > fence {
                                slot.retiring_diffusion = Some(RetiringDiffusionSlot {
                                    handle: req.handle,
                                    through: req.last_use,
                                    image_slot,
                                    #[cfg(test)]
                                    phase: req.phase,
                                    total_steps: req.spec.total_steps,
                                    completed_steps: req.completed_steps,
                                    #[cfg(test)]
                                    scheduled_steps: req.scheduled_steps,
                                });
                            } else if let Some(img_slot) = image_slot {
                                freed_image_slots.push(img_slot);
                            }
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps,
                                total_steps: lane.total_steps,
                                finished: true,
                                failed: true,
                                cancelled: false,
                            });
                        } else {
                            req.completed_steps += 1;
                            req.last_progress_ns = now_ns;
                            req.pending_publication_fence = Some(fence);
                            if req.completed_steps >= req.spec.total_steps {
                                req.phase = DiffusionPhase::Decode;
                            }
                            events.push(DiffusionCompletionEvent {
                                handle: lane.handle,
                                kind: submission.step.kind,
                                completed_steps: req.completed_steps,
                                total_steps: req.spec.total_steps,
                                finished: false,
                                failed: false,
                                cancelled: false,
                            });
                        }
                    }
                    GraphKind::DiffusionDecode => {
                        req.decode_in_flight = false;
                        let mut req = slot.diffusion.take().unwrap();
                        if let Some(img_slot) = req.image_slot.take() {
                            freed_image_slots.push(img_slot);
                        }
                        events.push(DiffusionCompletionEvent {
                            handle: lane.handle,
                            kind: submission.step.kind,
                            completed_steps: req.completed_steps,
                            total_steps: req.spec.total_steps,
                            finished: true,
                            failed,
                            cancelled: false,
                        });
                    }
                    _ => unreachable!(),
                }
            } else if let Some(ret) = slot
                .retiring_diffusion
                .as_mut()
                .filter(|ret| ret.handle == lane.handle)
            {
                if submission.step.kind == GraphKind::DiffusionDenoise && !failed {
                    ret.completed_steps = ret.completed_steps.saturating_add(1);
                }
                events.push(DiffusionCompletionEvent {
                    handle: lane.handle,
                    kind: submission.step.kind,
                    completed_steps: ret.completed_steps,
                    total_steps: ret.total_steps,
                    finished: false,
                    failed,
                    cancelled: true,
                });
            }
        }
        self.free_image_slots.extend(freed_image_slots);

        self.advance_retirement(fence)?;
        self.observe_diffusion_service(fence, &participants, &submission.solo_work_ms, timing);
        if self.text_enabled {
            self.refill_reservations()?;
        }

        Ok(events)
    }

    pub fn cancel_diffusion(&mut self, handle: RequestHandle) -> bool {
        let rgb_owner_matches = self
            .diffusion
            .as_ref()
            .is_some_and(|diff| {
                diff.rgb_buf_owner
                    .is_some_and(|owner| owner.slot == handle.slot as usize)
            });
        let completed = self.completed;
        let Some(slot) = self.slots.get_mut(handle.slot as usize) else {
            return false;
        };
        if slot
            .diffusion
            .as_ref()
            .is_none_or(|req| req.handle != handle)
        {
            return false;
        }
        let mut req = slot.diffusion.take().unwrap();
        let image_slot = req.image_slot.take();
        let waiting = req.last_use > completed || rgb_owner_matches;
        let image_slot_in_flight = req.last_use > completed;
        let retiring_image_slot = if image_slot_in_flight {
            image_slot
        } else {
            None
        };
        if waiting {
            slot.retiring_diffusion = Some(RetiringDiffusionSlot {
                handle: req.handle,
                through: req.last_use,
                image_slot: retiring_image_slot,
                #[cfg(test)]
                phase: req.phase,
                total_steps: req.spec.total_steps,
                completed_steps: req.completed_steps,
                #[cfg(test)]
                scheduled_steps: req.scheduled_steps,
            });
        }
        if !image_slot_in_flight && let Some(img_slot) = image_slot {
            self.free_image_slots.insert(img_slot);
        }
        true
    }

    pub fn diffusion_active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.diffusion.is_some())
            .count()
    }

    pub fn diffusion_retiring_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.retiring_diffusion.is_some())
            .count()
    }

    pub fn diffusion_cost_observation(
        &self,
        key: DiffusionCostKey,
    ) -> Option<(u64, Option<u64>, bool)> {
        self.diffusion.as_ref()?.costs.observation(key)
    }

    pub fn is_diffusion_cost_fresh(&self, key: DiffusionCostKey) -> bool {
        self.diffusion
            .as_ref()
            .is_some_and(|diff| diff.costs.is_fresh(key))
    }

    pub fn stale_diffusion_cost_keys(&self) -> Vec<DiffusionCostKey> {
        self.diffusion
            .as_ref()
            .map_or_else(Vec::new, |diff| diff.costs.stale_keys().collect())
    }

    #[cfg(test)]
    pub(crate) fn set_measured_diffusion_cost(&mut self, key: DiffusionCostKey, nanos: u64) {
        if let Some(diff) = self.diffusion.as_mut() {
            diff.costs.set_measured(key, nanos);
        }
    }

    fn live_diffusion_request(&self, handle: RequestHandle) -> Result<&LiveDiffusionRequest> {
        let slot = self
            .slots
            .get(handle.slot as usize)
            .ok_or("diffusion request slot out of bounds")?;
        slot.diffusion
            .as_ref()
            .filter(|req| req.handle == handle)
            .ok_or_else(|| "unknown or retired diffusion request handle".into())
    }

    fn make_diffusion_lane(&self, req: &LiveDiffusionRequest, step_index: u32) -> DiffusionLane {
        let slot = req.handle.slot as usize;
        let diff = self.diffusion.as_ref().unwrap();
        DiffusionLane {
            handle: req.handle,
            slot,
            generation: req.handle.generation,
            state_row: diff.catalog.state_row_for_slot(slot),
            step_index,
            total_steps: req.spec.total_steps,
            resolution_index: req.spec.resolution_index,
        }
    }

    fn measured_denoise_solo_ms(&self, profile: u32) -> Option<f64> {
        let diff = self.diffusion.as_ref()?;
        let b1 = diff
            .costs
            .duration(DiffusionCostKey {
                kind: GraphKind::DiffusionDenoise,
                profile,
                batch: 1,
            })
            .filter(|&ns| ns > 0);
        if let Some(ns) = b1 {
            return Some(ns as f64 / 1e6);
        }
        diff.catalog
            .denoise_graphs_for_profile(profile)
            .filter_map(|g| diff.costs.duration(g.cost_key()).filter(|&ns| ns > 0))
            .min()
            .map(|ns| ns as f64 / 1e6)
    }

    fn measured_stage_solo_ms(&self, req: &LiveDiffusionRequest, kind: GraphKind) -> f64 {
        let Some(diff) = self.diffusion.as_ref() else {
            return 0.0;
        };
        match kind {
            GraphKind::Vision => req
                .spec
                .vision_patches
                .get(req.vision_encoded)
                .and_then(|&patches| diff.catalog.vision_graph_for_patches(patches))
                .and_then(|(graph_index, _)| diff.catalog.vision_entry(graph_index))
                .and_then(|entry| diff.costs.duration(entry.cost_key()))
                .filter(|&ns| ns > 0)
                .map_or(0.0, |ns| ns as f64 / 1e6),
            GraphKind::DiffusionEncode => diff
                .costs
                .duration(req.encode_cost_key)
                .filter(|&ns| ns > 0)
                .map_or(0.0, |ns| ns as f64 / 1e6),
            GraphKind::DiffusionDenoise => self
                .measured_denoise_solo_ms(req.denoise_profile)
                .unwrap_or(0.0),
            GraphKind::DiffusionDecode => diff
                .costs
                .duration(req.decode_cost_key)
                .filter(|&ns| ns > 0)
                .map_or(0.0, |ns| ns as f64 / 1e6),
            _ => 0.0,
        }
    }

    fn effective_solo_durations_ms(&self, req: &LiveDiffusionRequest) -> (f64, f64, f64) {
        let diff = self.diffusion.as_ref().unwrap();
        let enc = diff
            .costs
            .duration(req.encode_cost_key)
            .filter(|&ns| ns > 0)
            .map(|ns| ns as f64 / 1e6);
        let den = self.measured_denoise_solo_ms(req.denoise_profile);
        let dec = diff
            .costs
            .duration(req.decode_cost_key)
            .filter(|&ns| ns > 0)
            .map(|ns| ns as f64 / 1e6);
        let fallback = den.or(enc).or(dec).unwrap_or(1.0);
        (
            enc.unwrap_or(fallback),
            den.unwrap_or(fallback),
            dec.unwrap_or(fallback),
        )
    }

    fn effective_vision_step_ms(&self, req: &LiveDiffusionRequest, patches: usize) -> f64 {
        let diff = self.diffusion.as_ref().unwrap();
        if let Some(ns) = diff
            .catalog
            .vision_graph_for_patches(patches)
            .and_then(|(graph_index, _)| diff.catalog.vision_entry(graph_index))
            .and_then(|entry| diff.costs.duration(entry.cost_key()))
            .filter(|&ns| ns > 0)
        {
            return ns as f64 / 1e6;
        }
        let (enc_ms, _, _) = self.effective_solo_durations_ms(req);
        enc_ms
    }

    fn remaining_solo_ms(&self, req: &LiveDiffusionRequest) -> f64 {
        let (enc_ms, den_ms, dec_ms) = self.effective_solo_durations_ms(req);
        match req.phase {
            DiffusionPhase::Vision => {
                let vision_ms: f64 = req.spec.vision_patches[req.vision_encoded..]
                    .iter()
                    .map(|&patches| self.effective_vision_step_ms(req, patches))
                    .sum();
                vision_ms + enc_ms + req.spec.total_steps as f64 * den_ms + dec_ms
            }
            DiffusionPhase::Encode => enc_ms + req.spec.total_steps as f64 * den_ms + dec_ms,
            DiffusionPhase::Denoise => {
                req.remaining_denoise_steps().max(1) as f64 * den_ms + dec_ms
            }
            DiffusionPhase::Decode => dec_ms,
        }
    }

    fn compute_coalescing_bonuses(&self, live_slots: &[usize]) -> [CoalesceBonus; REQUEST_LANES] {
        let mut bonuses = [CoalesceBonus::default(); REQUEST_LANES];
        let Some(diff) = self.diffusion.as_ref() else {
            return bonuses;
        };
        if !diff.policy.coalescing_enabled {
            return bonuses;
        }
        let mut profiles: Vec<u32> = Vec::new();
        for &slot in live_slots {
            let profile = self.slots[slot].diffusion.as_ref().unwrap().denoise_profile;
            if !profiles.contains(&profile) {
                profiles.push(profile);
            }
        }
        for profile in profiles {
            let denoisers: Vec<&LiveDiffusionRequest> = live_slots
                .iter()
                .filter_map(|&slot| self.slots[slot].diffusion.as_ref())
                .filter(|req| {
                    req.denoise_profile == profile
                        && req.phase == DiffusionPhase::Denoise
                        && req.remaining_denoise_steps() > 0
                })
                .collect();
            let encoders: Vec<(usize, &LiveDiffusionRequest)> = live_slots
                .iter()
                .filter_map(|&slot| self.slots[slot].diffusion.as_ref().map(|req| (slot, req)))
                .filter(|(_, req)| {
                    req.denoise_profile == profile
                        && req.phase == DiffusionPhase::Encode
                        && !req.encode_in_flight
                })
                .collect();
            if denoisers.is_empty() || encoders.is_empty() {
                continue;
            }
            let measured_den: Vec<(usize, f64)> = diff
                .catalog
                .denoise_graphs_for_profile(profile)
                .filter_map(|g| {
                    let ns = diff.costs.duration(g.cost_key()).filter(|&ns| ns > 0)?;
                    Some((g.batch_capacity, ns as f64 / 1e6))
                })
                .collect();
            if measured_den.is_empty() || self.measured_denoise_solo_ms(profile).is_none() {
                continue;
            }
            let best_rate = |n: usize| -> f64 {
                measured_den
                    .iter()
                    .map(|&(cap, ms)| n.min(cap) as f64 / ms)
                    .fold(0.0, f64::max)
            };

            let k = denoisers.len();
            let q = encoders.len();
            let base_rate = best_rate(k);
            if base_rate <= 0.0 {
                continue;
            }

            let mut anchor = diff.policy.job_value.ln().max(0.0);
            if diff.policy.fairness > 0.0 {
                for d in &denoisers {
                    if let Some(price) = d.service.tokens {
                        anchor = anchor.max(price.log_price(diff.policy.fairness));
                    }
                }
            }
            let mean_den_rate_at_anchor = denoisers
                .iter()
                .map(|d| {
                    let intrinsic =
                        (-anchor).exp() * (diff.policy.job_value / self.remaining_solo_ms(d));
                    let fair = if diff.policy.fairness > 0.0 {
                        d.service
                            .tokens
                            .map_or(0.0, |p| (p.log_price(diff.policy.fairness) - anchor).exp())
                    } else {
                        0.0
                    };
                    intrinsic + fair
                })
                .sum::<f64>()
                / k as f64;
            if mean_den_rate_at_anchor <= 0.0 {
                continue;
            }

            for (enc_slot, enc) in encoders {
                let Some(enc_ms) = diff
                    .costs
                    .duration(enc.encode_cost_key)
                    .filter(|&ns| ns > 0)
                    .map(|ns| ns as f64 / 1e6)
                else {
                    continue;
                };
                let overlap_steps = denoisers
                    .iter()
                    .map(|d| d.remaining_denoise_steps().min(enc.spec.total_steps) as f64)
                    .sum::<f64>()
                    / k as f64;
                if overlap_steps <= 0.0 {
                    continue;
                }
                let mut best_saved_time = 0.0f64;
                for added in 1..=q {
                    let next_rate = best_rate(k + added);
                    if next_rate <= base_rate {
                        continue;
                    }
                    let added_rate = best_rate(added);
                    if added_rate <= 0.0 {
                        continue;
                    }
                    let kf = k as f64;
                    let af = added as f64;
                    let kaf = (k + added) as f64;
                    let net_wait_saved = overlap_steps
                        * (kaf * (kf / base_rate) + (af * af) / added_rate
                            - (kaf * kaf) / next_rate)
                        - kf * af * enc_ms;
                    if net_wait_saved <= 0.0 {
                        continue;
                    }
                    let saved_time_per_enc =
                        overlap_steps * (kaf / af) * (1.0 - base_rate / next_rate) / base_rate;
                    if saved_time_per_enc > best_saved_time {
                        best_saved_time = saved_time_per_enc;
                    }
                }
                if best_saved_time > 0.0 {
                    bonuses[enc_slot] = CoalesceBonus {
                        anchor,
                        scaled_value: mean_den_rate_at_anchor * best_saved_time,
                    };
                }
            }
        }
        bonuses
    }

    /// Batch-feasible excluded-wait reference `sigma_i` across active `Denoise`
    /// streams together with the fastest incumbent denoise round work-time
    /// `b_served * T_den` (in stream-ms, or `0.0` when no measured denoiser is active).
    fn delivery_references_and_denoise_batch(
        &self,
        live_slots: &[usize],
    ) -> ([Option<service::DeliveryReference>; REQUEST_LANES], f64) {
        let mut references = [None; REQUEST_LANES];
        let Some(diff) = self.diffusion.as_ref() else {
            return (references, 0.0);
        };
        let mut active_denoisers: Vec<(usize, u32)> = Vec::new();
        for &slot in live_slots {
            let req = self.slots[slot].diffusion.as_ref().unwrap();
            if req.phase == DiffusionPhase::Denoise && req.remaining_denoise_steps() > 0 {
                active_denoisers.push((slot, req.denoise_profile));
            }
        }
        let total_denoisers = active_denoisers.len() as f64;
        if active_denoisers.is_empty() {
            return (references, 0.0);
        }

        let mut profiles: Vec<u32> = Vec::new();
        for &(_, profile) in &active_denoisers {
            if !profiles.contains(&profile) {
                profiles.push(profile);
            }
        }

        let mut best_incumbent = (f64::INFINITY, 0.0f64, 0u64);
        for profile in profiles {
            let streams = active_denoisers
                .iter()
                .filter(|&&(_, p)| p == profile)
                .count();
            let mut best_profile = (f64::INFINITY, 0.0f64, 0u64);
            for graph in diff.catalog.denoise_graphs_for_profile(profile) {
                let Some(ns) = diff.costs.duration(graph.cost_key()).filter(|&ns| ns > 0) else {
                    continue;
                };
                let served = graph.batch_capacity.min(streams);
                if served == 0 {
                    continue;
                }
                let served_f = served as f64;
                let cost = (ns as f64 / 1e6) / served_f;
                if cost < best_profile.0 || (cost == best_profile.0 && served_f > best_profile.1) {
                    best_profile = (cost, served_f, ns);
                }
                if cost < best_incumbent.0
                    || (cost == best_incumbent.0 && served_f > best_incumbent.1)
                {
                    best_incumbent = (cost, served_f, ns);
                }
            }
            for &(slot, p) in &active_denoisers {
                if p != profile {
                    continue;
                }
                let req = self.slots[slot].diffusion.as_ref().unwrap();
                let (per_delivery_ms, served_f) = if best_profile.0.is_finite() {
                    (best_profile.0, best_profile.1)
                } else {
                    let (_, den1_ms, _) = self.effective_solo_durations_ms(req);
                    (den1_ms, 1.0)
                };
                references[slot] = Some(service::DeliveryReference {
                    excluded_wait_ms: (total_denoisers - served_f).max(0.0) * per_delivery_ms,
                    served_share: (served_f / total_denoisers).min(1.0),
                });
            }
        }

        let incumbent_denoise_batch_ms = if best_incumbent.0.is_finite() {
            best_incumbent.1 * (best_incumbent.2 as f64 / 1e6)
        } else {
            0.0
        };
        (references, incumbent_denoise_batch_ms)
    }

    pub(super) fn compute_diffusion_lane_values(
        &self,
        live_slots: &[usize],
        effective_now: u64,
        window_ns: u64,
    ) -> ([LaneValue; REQUEST_LANES], f64, f64, [CoalesceBonus; REQUEST_LANES]) {
        let diff = self.diffusion.as_ref().unwrap();
        let bonuses = self.compute_coalescing_bonuses(live_slots);
        let mut values = [LaneValue::default(); REQUEST_LANES];
        let mut token_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let mut delivery_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let (references, incumbent_denoise_batch_ms) =
            self.delivery_references_and_denoise_batch(live_slots);

        let mut scale = 0.0f64.max(diff.policy.job_value.ln());
        if diff.policy.step_age_price > 0.0 {
            scale = scale.max(diff.policy.step_age_price.ln());
        }
        let reference_now = effective_now.saturating_add(window_ns);

        for &slot in live_slots {
            let req = self.slots[slot].diffusion.as_ref().unwrap();
            let projected = self.projected_diffusion_service(req);
            if let Some(log_bonus) = bonuses[slot].log_value() {
                scale = scale.max(log_bonus);
            }
            if diff.policy.fairness > 0.0
                && let Some(price) = projected.tokens
            {
                token_log[slot] = price.log_price(diff.policy.fairness);
                scale = scale.max(token_log[slot]);
            }
            if req.phase == DiffusionPhase::Denoise && req.remaining_denoise_steps() > 0 {
                if diff.policy.delivery_fairness > 0.0 {
                    let price = projected
                        .deliveries
                        .unwrap_or_else(|| ServicePrice::initial(1.0));
                    delivery_log[slot] = price.log_price(diff.policy.delivery_fairness);
                    scale = scale.max(delivery_log[slot]);
                }
                if let Some(reference) = references[slot] {
                    values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                    values[slot].age_price = diff.policy.step_age_price;
                    let last_delivery = self
                        .submissions
                        .values()
                        .filter(|sub| {
                            sub.as_diffusion().is_some_and(|d| {
                                d.step.kind == GraphKind::DiffusionDenoise
                                    && d.step.lanes.iter().any(|l| l.handle == req.handle)
                            })
                        })
                        .map(|sub| sub.expected_finish_ns)
                        .max()
                        .unwrap_or_else(|| req.last_output_ns.unwrap_or(req.last_progress_ns));
                    values[slot].age_ms =
                        reference_now.saturating_sub(last_delivery) as f64 / 1e6;
                }
            } else if matches!(req.phase, DiffusionPhase::Vision | DiffusionPhase::Encode)
                && diff.policy.step_age_price > 0.0
                && incumbent_denoise_batch_ms > 0.0
            {
                let wait_ms = reference_now.saturating_sub(req.arrival_ns) as f64 / 1e6;
                if wait_ms > 0.0 {
                    values[slot].first_output_value = incumbent_denoise_batch_ms * wait_ms;
                }
            }
        }

        let unit = (-scale).exp();
        let scaled_step_age_price = diff.policy.step_age_price * unit;
        let mut total_age_price = 0.0;
        for &slot in live_slots {
            let req = self.slots[slot].diffusion.as_ref().unwrap();
            let remaining = self.remaining_solo_ms(req);
            let output_token =
                unit * (diff.policy.job_value / remaining) + (token_log[slot] - scale).exp();
            values[slot].output_token = output_token;
            values[slot].delivery = (delivery_log[slot] - scale).exp();
            values[slot].age_price *= unit;
            if values[slot].first_output_value > 0.0 {
                values[slot].first_output_value *= scaled_step_age_price;
            }
            if req.phase == DiffusionPhase::Decode {
                let (_, _, dec_ms) = self.effective_solo_durations_ms(req);
                values[slot].terminal = output_token * dec_ms;
            }
            total_age_price += values[slot].age_price;
        }
        (values, total_age_price, scale, bonuses)
    }

    /// Compound value rate of `Encode(enc_slot)` followed by the highest-value
    /// `DiffusionDenoise` cohort containing `enc_slot`, gated by the exact
    /// completion-time batching threshold `t_b < ((b + 1) / 2) * t_1`.
    fn two_stage_encode_rate(
        &self,
        enc_slot: usize,
        encode_duration_ns: u64,
        encode_value: f64,
        live_slots: &[usize],
        values: &[LaneValue; REQUEST_LANES],
        total_age_price: f64,
    ) -> Option<f64> {
        let diff = self.diffusion.as_ref()?;
        let enc_req = self.slots[enc_slot].diffusion.as_ref().unwrap();
        let profile = enc_req.denoise_profile;
        let den1_ms = self.measured_denoise_solo_ms(profile)?;
        let peer_slots: Vec<usize> = live_slots
            .iter()
            .copied()
            .filter(|&slot| {
                let req = self.slots[slot].diffusion.as_ref().unwrap();
                req.denoise_profile == profile
                    && req.phase == DiffusionPhase::Denoise
                    && req.remaining_denoise_steps() > 0
            })
            .collect();
        if peer_slots.is_empty() {
            return None;
        }
        let encode_ms = encode_duration_ns as f64 / 1e6;
        let mut best: Option<f64> = None;

        for graph in diff.catalog.denoise_graphs_for_profile(profile) {
            if graph.batch_capacity < 2 {
                continue;
            }
            let Some(den_ns) = diff.costs.duration(graph.cost_key()).filter(|&ns| ns > 0) else {
                continue;
            };
            let den_ms = den_ns as f64 / 1e6;
            let total_horizon_ms = encode_ms + den_ms;
            let total_duration_ns = encode_duration_ns.saturating_add(den_ns);
            let enc_den_val =
                values[enc_slot].decode_within(den1_ms, encode_ms, total_horizon_ms);
            let preparing = [(enc_slot, encode_value + enc_den_val)];
            let peers: Vec<(usize, f64)> = peer_slots
                .iter()
                .map(|&slot| {
                    (
                        slot,
                        values[slot].decode_within(den1_ms, encode_ms, total_horizon_ms),
                    )
                })
                .collect();
            let max_batch = (peers.len() + 1).min(graph.batch_capacity);
            for batch_size in 2..=max_batch {
                if den_ms >= 0.5 * (batch_size as f64 + 1.0) * den1_ms {
                    continue;
                }
                if let Some((_, _, combined_val)) = best_two_stage_cohort::<REQUEST_LANES>(
                    &preparing,
                    &peers,
                    &[],
                    1,
                    batch_size,
                    1,
                ) {
                    let score =
                        ValueRate::new(total_duration_ns, combined_val, total_age_price).score;
                    if best.is_none_or(|prev| score > prev) {
                        best = Some(score);
                    }
                }
            }
        }
        best
    }

    fn build_denoise_candidate(
        &self,
        entry: DiffusionGraphEntry,
        mask: u64,
        offers: &[(usize, f64)],
        duration_ns: u64,
        total_age_price: f64,
        allow_barrier: bool,
        requires_empty_queue: bool,
    ) -> Option<Candidate> {
        if mask == 0 {
            return None;
        }
        let mut lanes = Vec::with_capacity(mask.count_ones() as usize);
        let mut total_value = 0.0f64;
        let mut reaches_final = false;
        let mut min_arrival_ns = u64::MAX;
        let mut min_admission_order = u64::MAX;
        let mut common_res: Option<usize> = None;
        let mut mixed_res = false;

        let mut bits = mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let req = self.slots[slot].diffusion.as_ref()?;
            let step_index = req.scheduled_steps;
            if step_index + 1 >= req.spec.total_steps {
                reaches_final = true;
            }
            let offer_value = offers
                .iter()
                .find(|(s, _)| *s == slot)
                .map_or(0.0, |&(_, v)| v);
            total_value += offer_value;
            min_arrival_ns = min_arrival_ns.min(req.arrival_ns);
            min_admission_order = min_admission_order.min(req.admission_order);
            match common_res {
                None => common_res = Some(req.spec.resolution_index),
                Some(prev) if prev != req.spec.resolution_index => mixed_res = true,
                _ => {}
            }
            lanes.push(self.make_diffusion_lane(req, step_index));
        }

        let blocks_following = reaches_final || requires_empty_queue;
        if blocks_following && !allow_barrier {
            return None;
        }

        Some(Candidate {
            entry,
            lanes,
            requires_empty_queue,
            blocks_following,
            resolution_index: if mixed_res { None } else { common_res },
            duration_ns,
            rate: ValueRate::new(duration_ns, total_value, total_age_price),
            min_arrival_ns,
            min_admission_order,
        })
    }

    fn compare_diffusion_candidates(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
        let a_disc = a.duration_ns == 0;
        let b_disc = b.duration_ns == 0;
        a_disc
            .cmp(&b_disc)
            .then_with(|| {
                let diff = a.rate.score - b.rate.score;
                let tol = SCORE_TIE_REL_EPS
                    * a.rate.score.abs().max(b.rate.score.abs()).max(1.0);
                if diff.abs() <= tol {
                    std::cmp::Ordering::Equal
                } else {
                    a.rate.score.total_cmp(&b.rate.score)
                }
            })
            .then_with(|| b.min_arrival_ns.cmp(&a.min_arrival_ns))
            .then_with(|| b.min_admission_order.cmp(&a.min_admission_order))
            .then_with(|| b.duration_ns.cmp(&a.duration_ns))
            .then_with(|| b.entry.batch_capacity.cmp(&a.entry.batch_capacity))
            .then_with(|| b.entry.graph_index.cmp(&a.entry.graph_index))
            .then_with(|| {
                b.lanes
                    .iter()
                    .map(|l| l.slot)
                    .cmp(a.lanes.iter().map(|l| l.slot))
            })
    }

    fn best_diffusion_candidate_index(candidates: &[Candidate]) -> Option<usize> {
        (0..candidates.len())
            .max_by(|&a, &b| Self::compare_diffusion_candidates(&candidates[a], &candidates[b]))
    }

    fn select_best_diffusion(mut candidates: Vec<Candidate>) -> Option<Candidate> {
        let best_idx = Self::best_diffusion_candidate_index(&candidates)?;
        Some(candidates.swap_remove(best_idx))
    }

    fn select_diffusion_refresh_candidate(
        &self,
        candidates: &[Candidate],
        ordinary_key: DiffusionCostKey,
        now_ns: u64,
    ) -> Option<usize> {
        let diff = self.diffusion.as_ref()?;
        let mut stale: Vec<DiffusionCostKey> = diff
            .costs
            .stale_keys_at(now_ns)
            .filter(|&key| key != ordinary_key)
            .collect();
        if stale.is_empty() {
            return None;
        }
        stale.sort_by_key(|&key| {
            (
                diff.costs.refresh_order(key),
                key.kind as u8,
                key.profile,
                key.batch,
            )
        });
        for key in stale {
            let best_for_key = candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.entry.cost_key() == key)
                .max_by(|(_, a), (_, b)| Self::compare_diffusion_candidates(a, b))
                .map(|(idx, _)| idx);
            if best_for_key.is_some() {
                return best_for_key;
            }
        }
        None
    }

    fn build_diffusion_plan(
        &self,
        candidate: Candidate,
        selection_log_scale: f64,
        now_ns: u64,
        is_refresh: bool,
    ) -> DiffusionPlan {
        let cost_key = candidate.entry.cost_key();
        let is_stale = self
            .diffusion
            .as_ref()
            .is_some_and(|diff| !diff.costs.is_fresh_at(cost_key, now_ns));
        let force_exclusive = is_refresh
            || candidate.duration_ns == 0
            || candidate.entry.has_output_bindings
            || is_stale;
        let requires_empty_queue = candidate.requires_empty_queue || force_exclusive;
        let blocks_following = candidate.blocks_following || force_exclusive;
        let (plan_origin, origin) = if is_refresh {
            (
                refresh::PlanOrigin::RefreshStart(cost_key),
                TimingOrigin::Refresh,
            )
        } else if candidate.duration_ns == 0 {
            (refresh::PlanOrigin::Discovery, TimingOrigin::Discovery)
        } else {
            (refresh::PlanOrigin::Ordinary, TimingOrigin::Ordinary)
        };
        DiffusionPlan {
            owner: Arc::clone(&self.plan_owner),
            step: DiffusionStep {
                graph_index: candidate.entry.graph_index,
                kind: candidate.entry.kind,
                lanes: candidate.lanes,
                requires_empty_queue,
                blocks_following,
                resolution_index: candidate.resolution_index,
            },
            duration_ns: candidate.duration_ns,
            rate: candidate.rate,
            origin,
            selection_log_scale,
            cost_key,
            plan_origin,
            selected_at_ns: now_ns,
        }
    }
}

/// Diffusion-only façade over `RequestScheduler`.
pub struct DiffusionScheduler(RequestScheduler);

impl DiffusionScheduler {
    pub fn new(catalog: DiffusionCatalog, policy: DiffusionPolicyConfig) -> Result<Self> {
        Ok(Self(RequestScheduler::new_diffusion(catalog, policy)?))
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn as_request_scheduler_mut(&mut self) -> &mut RequestScheduler {
        &mut self.0
    }

    pub fn catalog(&self) -> &DiffusionCatalog {
        self.0
            .diffusion_catalog()
            .expect("diffusion scheduler owns a diffusion catalog")
    }

    pub fn policy(&self) -> DiffusionPolicyConfig {
        self.0
            .diffusion_policy()
            .expect("diffusion scheduler owns a diffusion policy")
    }

    pub fn has_available_slot(&self) -> bool {
        self.0.has_available_slot()
    }

    pub fn has_available_image_slot(&self) -> bool {
        self.0.has_available_image_slot()
    }

    pub fn diffusion_image_slot(&self, handle: RequestHandle) -> Result<Option<usize>> {
        self.0.diffusion_image_slot(handle)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn diffusion_awaits_vision(&self, handle: RequestHandle) -> bool {
        self.0.diffusion_awaits_vision(handle)
    }

    pub fn diffusion_conditioned_inputs_ready(
        &mut self,
        handle: RequestHandle,
        ready: bool,
    ) -> Result<()> {
        self.0.diffusion_conditioned_inputs_ready(handle, ready)
    }

    pub fn advance_to(&mut self, now_ns: u64) -> Result<()> {
        self.0.advance_to(now_ns)
    }

    pub fn admit(&mut self, spec: DiffusionRequestSpec, now_ns: u64) -> Result<RequestHandle> {
        self.0.advance_to(now_ns)?;
        self.0.admit_diffusion(spec)
    }

    pub fn published_output(
        &mut self,
        handle: RequestHandle,
        fence: Fence,
        now_ns: u64,
    ) -> Result<()> {
        self.0.advance_to(now_ns)?;
        self.0.published_diffusion_output(handle, fence)
    }

    pub fn plan(&self, now_ns: u64) -> Option<DiffusionPlan> {
        self.0.plan_diffusion_at(now_ns)
    }

    pub fn commit(&mut self, plan: &DiffusionPlan, fence: Fence, now_ns: u64) -> Result<()> {
        self.0.advance_to(now_ns)?;
        self.0.commit_diffusion(plan, fence)
    }

    pub fn complete(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: ExecutionTiming,
        now_ns: u64,
    ) -> Result<Vec<DiffusionCompletionEvent>> {
        self.0.advance_to(now_ns)?;
        self.0.complete_diffusion(fence, records, timing)
    }

    pub fn cancel(&mut self, handle: RequestHandle) -> bool {
        self.0.cancel_diffusion(handle)
    }

    pub fn has_active_or_queued(&self) -> bool {
        self.0.resources_in_flight()
    }

    pub fn outstanding_frames(&self) -> usize {
        self.0.outstanding_frames()
    }

    pub fn active_count(&self) -> usize {
        self.0.diffusion_active_count()
    }

    pub fn retiring_count(&self) -> usize {
        self.0.diffusion_retiring_count()
    }

    pub fn free_slots(&self) -> usize {
        self.0.free_slot_count()
    }

    pub fn submitted_fence(&self) -> Fence {
        self.0.submitted()
    }

    pub fn completed_fence(&self) -> Fence {
        self.0.completed()
    }

    pub fn cost_observation(&self, key: DiffusionCostKey) -> Option<(u64, Option<u64>, bool)> {
        self.0.diffusion_cost_observation(key)
    }

    pub fn is_cost_fresh(&self, key: DiffusionCostKey) -> bool {
        self.0.is_diffusion_cost_fresh(key)
    }

    pub fn stale_cost_keys(&self) -> Vec<DiffusionCostKey> {
        self.0.stale_diffusion_cost_keys()
    }

    pub fn release_after_shutdown(&mut self, drained: bool) -> Result<()> {
        self.0.release_after_shutdown(&Shutdown {
            drained,
            error: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_measured_cost(&mut self, key: DiffusionCostKey, nanos: u64) {
        self.0.set_measured_diffusion_cost(key, nanos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};

    const MS: u64 = 1_000_000;

    fn gpu_timing(ns: u64, queued: bool) -> ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        ExecutionTiming {
            gpu_ns,
            wall_ns: ns,
            queued,
            readiness: None,
            grammar_wait_ns: None,
        }
    }

    pub(super) fn make_catalog(
        max_active: usize,
        resolutions: &[(u32, u32, usize)],
        denoise_batches: &[usize],
        min_steps: u32,
        max_steps: u32,
    ) -> DiffusionCatalog {
        use crate::execution::{BufferDescriptor, Dtype, OutputReadback};
        use crate::model::{
            VisionCapabilities,
            contract::{
                CacheContract, FrontendContract, GraphContract, GraphOperation, IterationBounds,
                OutputBinding, OutputKind, PreparedContract,
            },
        };

        let mut graphs = vec![GraphDescriptor {
            grammar_delivery: false,
            name: "encode_b1_512".into(),
            kind: GraphKind::DiffusionEncode,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 1,
            token_capacity: 512,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            output_bindings: vec![],
            input_bindings: vec![],
            tuned_bindings: vec![],
        }];
        let mut contract_graphs = vec![GraphContract {
            graph: "encode_b1_512".into(),
            kind: GraphOperation::DiffusionEncode,
            inputs: vec![],
            state: vec![],
            state_rows_per_request: 1,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
            outputs: vec![],
        }];
        let mut buffers = Vec::new();
        let mut next_addr = 0x100_000usize;
        let mut seen_patches = Vec::new();
        for &(_, _, patch_tokens) in resolutions {
            if !seen_patches.contains(&patch_tokens) {
                seen_patches.push(patch_tokens);
                for &batch in denoise_batches {
                    let name = format!("denoise_p{patch_tokens}_b{batch}");
                    graphs.push(GraphDescriptor {
                        grammar_delivery: false,
                        name: name.clone(),
                        kind: GraphKind::DiffusionDenoise,
                        sampling_mode: SamplingMode::General,
                        handle: 1,
                        batch_capacity: batch,
                        token_capacity: patch_tokens,
                        prefill_capacity: 0,
                        packed_token_capacity: 0,
                        draft_tokens: 0,
                        confidence_width: 0,
                        estimated_duration_ns: 0,
                        output_bindings: vec![],
                        input_bindings: vec![],
                        tuned_bindings: vec![],
                    });
                    contract_graphs.push(GraphContract {
                        graph: name,
                        kind: GraphOperation::DiffusionDenoise,
                        inputs: vec![],
                        state: vec![],
                        state_rows_per_request: 1,
                        draft_cursor: None,
                        embedding_tables: vec![],
                        pending_token: None,
                        tuned_bindings: vec![],
                        outputs: vec![],
                    });
                }
            }
        }
        for (idx, &(width, height, patch_tokens)) in resolutions.iter().enumerate() {
            let buf_name = format!("rgb_out_{idx}");
            let w = width as usize;
            let h = height as usize;
            let nbytes = h * w * 3;
            buffers.push(BufferDescriptor {
                name: buf_name.clone(),
                address: next_addr,
                nbytes,
                dtype: Dtype::Uint8,
                shape: vec![1, h, w, 3],
                strides: vec![nbytes, w * 3, 3, 1],
            });
            next_addr += nbytes.next_multiple_of(4096);
            let name = format!("decode_{width}x{height}");
            graphs.push(GraphDescriptor {
                grammar_delivery: false,
                name: name.clone(),
                kind: GraphKind::DiffusionDecode,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: patch_tokens,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![OutputReadback {
                    buffer_name: buf_name.clone(),
                    rank_zero_only: true,
                }],
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
            contract_graphs.push(GraphContract {
                graph: name,
                kind: GraphOperation::DiffusionDecode,
                inputs: vec![],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
                outputs: vec![OutputBinding {
                    buffer: buf_name,
                    kind: OutputKind::ImageRgbU8,
                    rate_hz: 0,
                    default_variant: idx == 0,
                }],
            });
        }
        let contract = PreparedContract {
            version: 3,
            vocabulary: 0,
            input_vocabulary: 1024,
            vision: VisionCapabilities::disabled(),
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: contract_graphs,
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
            iteration_bounds: Some(IterationBounds {
                default_steps: min_steps,
                min_steps,
                max_steps,
            }),
            audio_input: Default::default(),
        };
        let manifest = ExecutionManifest {
            grammar_delivery: None,
            engram: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: 8,
            context: 0,
            device: 0,
            max_active,
            input_frame_bytes: 4096,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers,
            graphs,
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };
        DiffusionCatalog::from_contract(&manifest, &contract).unwrap()
    }

    fn seed_costs(
        scheduler: &mut DiffusionScheduler,
        encode_ms: u64,
        denoise_ms_by_batch: &[(usize, u64)],
        decode_ms: u64,
    ) {
        let catalog = scheduler.catalog().clone();
        for g in &catalog.encode_graphs {
            scheduler.set_measured_cost(g.cost_key(), encode_ms * MS);
        }
        for g in &catalog.denoise_graphs {
            let ms = denoise_ms_by_batch
                .iter()
                .find(|(b, _)| *b == g.batch_capacity)
                .map(|&(_, ms)| ms)
                .unwrap();
            scheduler.set_measured_cost(g.cost_key(), ms * MS);
        }
        for g in &catalog.decode_graphs {
            scheduler.set_measured_cost(g.cost_key(), decode_ms * MS);
        }
    }

    fn ok_records(state_rows: usize, step: &DiffusionStep, fence: Fence) -> Vec<CompletionRecord> {
        let mut records = vec![CompletionRecord::default(); state_rows];
        for lane in &step.lanes {
            records[lane.slot] = CompletionRecord {
                generation: lane.generation as i64,
                submission_sequence: fence.0 as i64,
                status: 1,
                ..Default::default()
            };
        }
        records
    }

    fn run_serial_burst(
        scheduler: &mut DiffusionScheduler,
        mut now_ns: u64,
    ) -> (BTreeMap<u32, u64>, Vec<(GraphKind, Vec<u32>, u64)>) {
        let mut completions = BTreeMap::new();
        let mut trace = Vec::new();
        let mut next_fence = scheduler.submitted_fence().0 + 1;
        while let Some(plan) = scheduler.plan(now_ns) {
            let fence = Fence(next_fence);
            next_fence += 1;
            let dur_ns = if plan.duration_ns > 0 {
                plan.duration_ns
            } else {
                50 * MS
            };
            let lanes: Vec<u32> = plan.step.lanes.iter().map(|l| l.handle.slot).collect();
            scheduler.commit(&plan, fence, now_ns).unwrap();
            now_ns += dur_ns;
            trace.push((plan.step.kind, lanes, now_ns));
            let records = ok_records(scheduler.catalog().state_rows, &plan.step, fence);
            let events = scheduler
                .complete(fence, &records, gpu_timing(dur_ns, false), now_ns)
                .unwrap();
            for event in events {
                if event.cancelled || event.failed {
                    continue;
                }
                if event.kind == GraphKind::DiffusionDenoise {
                    scheduler
                        .published_output(event.handle, fence, now_ns)
                        .unwrap();
                } else if event.finished {
                    completions.insert(event.handle.slot, now_ns);
                }
            }
        }
        (completions, trace)
    }

    #[test]
    fn b1_identical_burst_runs_to_completion_in_fifo_order() {
        let catalog = make_catalog(4, &[(1024, 1024, 4096)], &[1], 1, 50);
        let mut scheduler =
            DiffusionScheduler::new(catalog, DiffusionPolicyConfig::throughput()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                scheduler
                    .admit(
                        DiffusionRequestSpec {
                            resolution_index: 0,
                            prompt_tokens: 64,
                            total_steps: 28,
                            vision_patches: Vec::new(),
                        },
                        0,
                    )
                    .unwrap()
            })
            .collect();

        let (completions, _) = run_serial_burst(&mut scheduler, 0);
        assert_eq!(completions.len(), 4);
        // Solo duration per request: 80 + 28 * 50 + 100 = 1580 ms.
        for (idx, handle) in handles.iter().enumerate() {
            let expected_ns = (idx as u64 + 1) * 1580 * MS;
            assert_eq!(completions[&handle.slot], expected_ns);
        }
    }

    #[test]
    fn b1_mixed_6_and_28_step_finishes_short_requests_first() {
        let catalog = make_catalog(4, &[(1024, 1024, 4096)], &[1], 1, 50);
        let mut scheduler =
            DiffusionScheduler::new(catalog, DiffusionPolicyConfig::throughput()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);

        let long0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 64,
                    total_steps: 28,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let long1 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 64,
                    total_steps: 28,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let short0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 64,
                    total_steps: 6,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let short1 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 64,
                    total_steps: 6,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();

        let (completions, _) = run_serial_burst(&mut scheduler, 0);
        assert_eq!(completions[&short0.slot], 480 * MS);
        assert_eq!(completions[&short1.slot], 960 * MS);
        assert_eq!(completions[&long0.slot], (960 + 1580) * MS);
        assert_eq!(completions[&long1.slot], (960 + 3160) * MS);
    }

    #[test]
    fn balanced_policy_delivers_smooth_per_step_progress_across_concurrent_streams() {
        let measure = |policy: DiffusionPolicyConfig| {
            let catalog = make_catalog(4, &[(1024, 1024, 4096)], &[1], 1, 50);
            let mut scheduler = DiffusionScheduler::new(catalog, policy).unwrap();
            seed_costs(&mut scheduler, 80, &[(1, 50)], 100);
            for _ in 0..4 {
                scheduler
                    .admit(
                        DiffusionRequestSpec {
                            resolution_index: 0,
                            prompt_tokens: 64,
                            total_steps: 28,
                            vision_patches: Vec::new(),
                        },
                        0,
                    )
                    .unwrap();
            }
            let (done, trace) = run_serial_burst(&mut scheduler, 0);
            assert_eq!(done.len(), 4);
            let mut step_times: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
            for (kind, lanes, end_ns) in trace {
                if kind == GraphKind::DiffusionDenoise {
                    for slot in lanes {
                        step_times.entry(slot).or_default().push(end_ns);
                    }
                }
            }
            let max_gap_ns = step_times
                .values()
                .flat_map(|ts| ts.windows(2).map(|w| w[1] - w[0]))
                .max()
                .unwrap_or(0);
            let max_ttfs_ns = step_times.values().map(|ts| ts[0]).max().unwrap_or(0);
            let max_ttfc_ns = *done.values().max().unwrap();
            (max_gap_ns, max_ttfs_ns, max_ttfc_ns)
        };

        let (bal_gap, bal_ttfs, bal_max_ttfc) = measure(DiffusionPolicyConfig::default());
        let (_, tp_ttfs, tp_max_ttfc) = measure(DiffusionPolicyConfig::throughput());
        assert!(
            bal_gap <= 400 * MS,
            "balanced max inter-step gap {bal_gap} ns exceeded 400 ms"
        );
        assert!(
            bal_ttfs < tp_ttfs / 2,
            "balanced max time-to-first-step {bal_ttfs} ns must beat throughput {tp_ttfs} ns by >2x"
        );
        assert_eq!(
            bal_max_ttfc, tp_max_ttfc,
            "balanced must not regress makespan/p99 TTFC on identical B=1 bursts"
        );

        // Verify published_output validation guards.
        let catalog = make_catalog(2, &[(512, 512, 1024)], &[1], 1, 10);
        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);
        let h0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 16,
                    total_steps: 2,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let p_enc = scheduler.plan(0).unwrap();
        scheduler.commit(&p_enc, Fence(1), 0).unwrap();
        scheduler
            .complete(
                Fence(1),
                &ok_records(2, &p_enc.step, Fence(1)),
                gpu_timing(80 * MS, false),
                80 * MS,
            )
            .unwrap();
        // Encode produces no per-step progress output.
        assert!(scheduler.published_output(h0, Fence(1), 80 * MS).is_err());

        let p_d0 = scheduler.plan(80 * MS).unwrap();
        scheduler.commit(&p_d0, Fence(2), 80 * MS).unwrap();
        scheduler
            .complete(
                Fence(2),
                &ok_records(2, &p_d0.step, Fence(2)),
                gpu_timing(50 * MS, false),
                130 * MS,
            )
            .unwrap();
        // Wrong fence fails; matching fence succeeds and is idempotent on the same fence.
        assert!(scheduler.published_output(h0, Fence(1), 130 * MS).is_err());
        scheduler.published_output(h0, Fence(2), 130 * MS).unwrap();
        scheduler.published_output(h0, Fence(2), 130 * MS).unwrap();
        assert_eq!(
            scheduler.0.slots[h0.slot as usize]
                .diffusion
                .as_ref()
                .unwrap()
                .published_deliveries,
            1
        );
    }

    #[test]
    fn strong_scaling_coalesces_to_b4_and_weak_scaling_stays_serial_b1() {
        // Strong scaling: B=1 50ms, B=2 60ms, B=4 85ms -> coalesces all 4 requests under both policies.
        for policy in [DiffusionPolicyConfig::default(), DiffusionPolicyConfig::throughput()] {
            let strong_cat = make_catalog(4, &[(1024, 1024, 4096)], &[1, 2, 4], 1, 50);
            let mut strong = DiffusionScheduler::new(strong_cat, policy).unwrap();
            seed_costs(&mut strong, 80, &[(1, 50), (2, 60), (4, 85)], 100);
            for _ in 0..4 {
                strong
                    .admit(
                        DiffusionRequestSpec {
                            resolution_index: 0,
                            prompt_tokens: 64,
                            total_steps: 28,
                            vision_patches: Vec::new(),
                        },
                        0,
                    )
                    .unwrap();
            }
            let (strong_done, strong_trace) = run_serial_burst(&mut strong, 0);
            assert_eq!(strong_done.len(), 4);
            let strong_denoise: Vec<_> = strong_trace
                .iter()
                .filter(|(k, _, _)| *k == GraphKind::DiffusionDenoise)
                .collect();
            assert_eq!(strong_denoise.len(), 28);
            assert!(strong_denoise.iter().all(|(_, lanes, _)| lanes.len() == 4));
        }

        // Weak scaling: B=1 50ms, B=2 96ms, B=4 192ms -> throughput avoids harmful coalescing.
        let weak_cat = make_catalog(4, &[(1024, 1024, 4096)], &[1, 2, 4], 1, 50);
        let mut weak =
            DiffusionScheduler::new(weak_cat, DiffusionPolicyConfig::throughput()).unwrap();
        seed_costs(&mut weak, 80, &[(1, 50), (2, 96), (4, 192)], 100);
        for _ in 0..4 {
            weak.admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 64,
                    total_steps: 28,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        }
        let (weak_done, weak_trace) = run_serial_burst(&mut weak, 0);
        assert_eq!(weak_done.len(), 4);
        let weak_denoise: Vec<_> = weak_trace
            .iter()
            .filter(|(k, _, _)| *k == GraphKind::DiffusionDenoise)
            .collect();
        assert_eq!(weak_denoise.len(), 4 * 28);
        assert!(weak_denoise.iter().all(|(_, lanes, _)| lanes.len() == 1));
    }

    #[test]
    fn two_frame_pipelining_chains_trailing_barrier_on_final_denoise_step() {
        let catalog = make_catalog(2, &[(1024, 1024, 4096)], &[1], 1, 10);
        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);

        let h0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 32,
                    total_steps: 3,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();

        // Encode is exclusive: requires_empty_queue and blocks_following.
        let p_enc = scheduler.plan(0).unwrap();
        assert_eq!(p_enc.step.kind, GraphKind::DiffusionEncode);
        assert!(p_enc.step.requires_empty_queue);
        assert!(p_enc.step.blocks_following);
        scheduler.commit(&p_enc, Fence(1), 0).unwrap();
        assert!(scheduler.plan(0).is_none());
        let rec_enc = ok_records(2, &p_enc.step, Fence(1));
        scheduler
            .complete(Fence(1), &rec_enc, gpu_timing(80 * MS, false), 80 * MS)
            .unwrap();

        // Step 0 and step 1 pipeline across two frames without barriers.
        let p_d0 = scheduler.plan(80 * MS).unwrap();
        assert_eq!(p_d0.step.kind, GraphKind::DiffusionDenoise);
        assert_eq!(p_d0.step.lanes[0].step_index, 0);
        assert!(!p_d0.step.requires_empty_queue);
        assert!(!p_d0.step.blocks_following);
        scheduler.commit(&p_d0, Fence(2), 80 * MS).unwrap();

        let p_d1 = scheduler.plan(80 * MS).unwrap();
        assert_eq!(p_d1.step.kind, GraphKind::DiffusionDenoise);
        assert_eq!(p_d1.step.lanes[0].step_index, 1);
        assert!(!p_d1.step.requires_empty_queue);
        assert!(!p_d1.step.blocks_following);
        scheduler.commit(&p_d1, Fence(3), 80 * MS).unwrap();
        assert_eq!(scheduler.outstanding_frames(), 2);
        assert!(scheduler.plan(80 * MS).is_none());

        // Complete step 0: step 2 (final step N - 1) chains behind step 1 with blocks_following.
        let rec_d0 = ok_records(2, &p_d0.step, Fence(2));
        scheduler
            .complete(Fence(2), &rec_d0, gpu_timing(50 * MS, true), 130 * MS)
            .unwrap();

        let p_d2 = scheduler.plan(130 * MS).unwrap();
        assert_eq!(p_d2.step.kind, GraphKind::DiffusionDenoise);
        assert_eq!(p_d2.step.lanes[0].step_index, 2);
        assert!(!p_d2.step.requires_empty_queue);
        assert!(p_d2.step.blocks_following);
        scheduler.commit(&p_d2, Fence(4), 130 * MS).unwrap();
        // Trailing barrier blocks further scheduling until drained.
        assert!(scheduler.plan(130 * MS).is_none());

        let rec_d1 = ok_records(2, &p_d1.step, Fence(3));
        scheduler
            .complete(Fence(3), &rec_d1, gpu_timing(50 * MS, true), 180 * MS)
            .unwrap();
        assert!(scheduler.plan(180 * MS).is_none());

        let rec_d2 = ok_records(2, &p_d2.step, Fence(4));
        scheduler
            .complete(Fence(4), &rec_d2, gpu_timing(50 * MS, true), 230 * MS)
            .unwrap();

        // Decode is exclusive and completes the request.
        let p_dec = scheduler.plan(230 * MS).unwrap();
        assert_eq!(p_dec.step.kind, GraphKind::DiffusionDecode);
        assert!(p_dec.step.requires_empty_queue);
        assert!(p_dec.step.blocks_following);
        assert_eq!(p_dec.step.resolution_index, Some(0));
        scheduler.commit(&p_dec, Fence(5), 230 * MS).unwrap();
        assert!(scheduler.plan(230 * MS).is_none());

        let rec_dec = ok_records(2, &p_dec.step, Fence(5));
        let events = scheduler
            .complete(Fence(5), &rec_dec, gpu_timing(100 * MS, false), 330 * MS)
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].handle, h0);
        assert!(events[0].finished && !events[0].failed && !events[0].cancelled);
        assert!(!scheduler.has_active_or_queued());
    }

    #[test]
    fn cancellation_mid_encode_denoise_and_decode_retains_ownership_until_fence() {
        let catalog = make_catalog(1, &[(512, 512, 1024)], &[1], 1, 10);
        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);
        let spec = DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps: 2,
            vision_patches: Vec::new(),
        };

        // 1. Mid-encode cancellation.
        let h1 = scheduler.admit(spec.clone(), 0).unwrap();
        let p_enc = scheduler.plan(0).unwrap();
        scheduler.commit(&p_enc, Fence(1), 0).unwrap();
        assert!(scheduler.cancel(h1));
        assert!(!scheduler.cancel(h1));
        assert_eq!(scheduler.active_count(), 0);
        assert_eq!(scheduler.retiring_count(), 1);
        assert!(scheduler.admit(spec.clone(), 10 * MS).is_err());
        let events = scheduler
            .complete(
                Fence(1),
                &ok_records(1, &p_enc.step, Fence(1)),
                gpu_timing(80 * MS, false),
                80 * MS,
            )
            .unwrap();
        assert!(events[0].cancelled && !events[0].finished);
        assert_eq!(scheduler.retiring_count(), 0);

        // 2. Mid-denoise cancellation with two pipelined frames in flight.
        let h2 = scheduler.admit(spec.clone(), 80 * MS).unwrap();
        let p_enc = scheduler.plan(80 * MS).unwrap();
        scheduler.commit(&p_enc, Fence(2), 80 * MS).unwrap();
        scheduler
            .complete(
                Fence(2),
                &ok_records(1, &p_enc.step, Fence(2)),
                gpu_timing(80 * MS, false),
                160 * MS,
            )
            .unwrap();
        let p_d0 = scheduler.plan(160 * MS).unwrap();
        scheduler.commit(&p_d0, Fence(3), 160 * MS).unwrap();
        let p_d1 = scheduler.plan(160 * MS).unwrap();
        scheduler.commit(&p_d1, Fence(4), 160 * MS).unwrap();
        assert!(scheduler.cancel(h2));
        // Completing fence 3 must keep the slot retiring until fence 4 finishes.
        let e3 = scheduler
            .complete(
                Fence(3),
                &ok_records(1, &p_d0.step, Fence(3)),
                gpu_timing(50 * MS, true),
                210 * MS,
            )
            .unwrap();
        assert!(e3[0].cancelled && !e3[0].finished);
        assert_eq!(scheduler.retiring_count(), 1);
        assert!(scheduler.admit(spec.clone(), 210 * MS).is_err());
        let e4 = scheduler
            .complete(
                Fence(4),
                &ok_records(1, &p_d1.step, Fence(4)),
                gpu_timing(50 * MS, true),
                260 * MS,
            )
            .unwrap();
        assert!(e4[0].cancelled && !e4[0].finished);
        assert_eq!(scheduler.retiring_count(), 0);

        // 3. Mid-decode cancellation preserves rgbBufOwner and suppresses output publication.
        let h3 = scheduler.admit(spec.clone(), 260 * MS).unwrap();
        let p_enc = scheduler.plan(260 * MS).unwrap();
        scheduler.commit(&p_enc, Fence(5), 260 * MS).unwrap();
        scheduler
            .complete(
                Fence(5),
                &ok_records(1, &p_enc.step, Fence(5)),
                gpu_timing(80 * MS, false),
                340 * MS,
            )
            .unwrap();
        for (i, f) in [(0, Fence(6)), (1, Fence(7))] {
            let t = 340 * MS + i * 50 * MS;
            let p_d = scheduler.plan(t).unwrap();
            scheduler.commit(&p_d, f, t).unwrap();
            scheduler
                .complete(
                    f,
                    &ok_records(1, &p_d.step, f),
                    gpu_timing(50 * MS, false),
                    t + 50 * MS,
                )
                .unwrap();
        }
        let p_dec = scheduler.plan(440 * MS).unwrap();
        assert_eq!(p_dec.step.kind, GraphKind::DiffusionDecode);
        scheduler.commit(&p_dec, Fence(8), 440 * MS).unwrap();
        assert!(scheduler.cancel(h3));
        assert!(scheduler.0.diffusion.as_ref().unwrap().rgb_buf_owner.is_some());
        assert_eq!(scheduler.retiring_count(), 1);
        assert!(scheduler.admit(spec, 450 * MS).is_err());
        let e8 = scheduler
            .complete(
                Fence(8),
                &ok_records(1, &p_dec.step, Fence(8)),
                gpu_timing(100 * MS, false),
                540 * MS,
            )
            .unwrap();
        assert!(e8[0].cancelled && !e8[0].finished);
        assert!(scheduler.0.diffusion.as_ref().unwrap().rgb_buf_owner.is_none());
        assert!(!scheduler.has_active_or_queued());
    }

    #[test]
    fn shutdown_drain_requires_confirmation_before_releasing_ownership() {
        let catalog = make_catalog(2, &[(512, 512, 1024)], &[1], 1, 10);
        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        let spec = DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps: 2,
            vision_patches: Vec::new(),
        };
        let _h0 = scheduler.admit(spec, 0).unwrap();
        let plan = scheduler.plan(0).unwrap();
        scheduler.commit(&plan, Fence(1), 0).unwrap();

        assert!(scheduler.release_after_shutdown(false).is_err());
        assert!(scheduler.has_active_or_queued());
        assert_eq!(scheduler.outstanding_frames(), 1);
        assert_eq!(scheduler.active_count(), 1);

        scheduler.release_after_shutdown(true).unwrap();
        assert!(!scheduler.has_active_or_queued());
        assert_eq!(scheduler.outstanding_frames(), 0);
        assert_eq!(scheduler.active_count(), 0);
        assert_eq!(scheduler.free_slots(), 2);
        assert_eq!(scheduler.completed_fence(), scheduler.submitted_fence());
    }

    #[test]
    fn shared_patch_tokens_batch_in_denoise_while_disjoint_buckets_stay_isolated() {
        // 1024x512 and 512x1024 share patch_tokens = 2048 -> batch together in DiffusionDenoise
        // and use separate DiffusionDecode graphs; 512x512 has disjoint patch_tokens = 1024.
        let catalog = make_catalog(
            4,
            &[(1024, 512, 2048), (512, 1024, 2048), (512, 512, 1024)],
            &[1, 2],
            1,
            50,
        );
        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50), (2, 60)], 100);

        let h0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 32,
                    total_steps: 10,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let h1 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 1,
                    prompt_tokens: 32,
                    total_steps: 10,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();

        let (done, trace) = run_serial_burst(&mut scheduler, 0);
        assert_eq!(done.len(), 2);
        assert!(done.contains_key(&h0.slot) && done.contains_key(&h1.slot));
        let denoise_steps: Vec<_> = trace
            .iter()
            .filter(|(k, _, _)| *k == GraphKind::DiffusionDenoise)
            .collect();
        assert_eq!(denoise_steps.len(), 10);
        assert!(denoise_steps.iter().all(|(_, lanes, _)| lanes.len() == 2));

        // Disjoint patch-token buckets must not pre-encode the second bucket before the first decodes in throughput mode.
        let disjoint_cat = make_catalog(
            4,
            &[(1024, 1024, 4096), (512, 512, 1024)],
            &[1, 2],
            1,
            50,
        );
        let mut disjoint =
            DiffusionScheduler::new(disjoint_cat, DiffusionPolicyConfig::throughput()).unwrap();
        seed_costs(&mut disjoint, 80, &[(1, 50), (2, 60)], 100);
        disjoint
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 32,
                    total_steps: 10,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        disjoint
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 1,
                    prompt_tokens: 32,
                    total_steps: 10,
                    vision_patches: Vec::new(),
                },
                0,
            )
            .unwrap();
        let (_, disjoint_trace) = run_serial_burst(&mut disjoint, 0);
        let first_decode = disjoint_trace
            .iter()
            .position(|(k, _, _)| *k == GraphKind::DiffusionDecode)
            .unwrap();
        let encodes_before_first_decode = disjoint_trace[..first_decode]
            .iter()
            .filter(|(k, _, _)| *k == GraphKind::DiffusionEncode)
            .count();
        assert_eq!(encodes_before_first_decode, 1);
    }

    #[test]
    fn staggered_backlog_preserves_fifo_order_without_lifo_inversion() {
        for policy in [DiffusionPolicyConfig::default(), DiffusionPolicyConfig::throughput()] {
            let catalog = make_catalog(8, &[(1024, 1024, 4096)], &[1], 1, 50);
            let mut scheduler = DiffusionScheduler::new(catalog, policy).unwrap();
            seed_costs(&mut scheduler, 80, &[(1, 50)], 100);

            let mut next_arrival_idx = 0usize;
            let mut handles = Vec::new();
            let mut completions = std::collections::HashMap::new();
            let mut now_ns = 0u64;
            let mut next_fence = 1u64;

            while next_arrival_idx < 6 || scheduler.has_active_or_queued() {
                while next_arrival_idx < 6 && (next_arrival_idx as u64) * 40 * MS <= now_ns {
                    let h = scheduler
                        .admit(
                            DiffusionRequestSpec {
                                resolution_index: 0,
                                prompt_tokens: 32,
                                total_steps: 28,
                                vision_patches: Vec::new(),
                            },
                            now_ns,
                        )
                        .unwrap();
                    handles.push(h);
                    next_arrival_idx += 1;
                }
                if let Some(plan) = scheduler.plan(now_ns) {
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    let dur = plan.duration_ns;
                    scheduler.commit(&plan, fence, now_ns).unwrap();
                    now_ns += dur;
                    let records = ok_records(scheduler.catalog().state_rows, &plan.step, fence);
                    let events = scheduler
                        .complete(fence, &records, gpu_timing(dur, false), now_ns)
                        .unwrap();
                    for event in events {
                        if event.cancelled || event.failed {
                            continue;
                        }
                        if event.kind == GraphKind::DiffusionDenoise {
                            scheduler
                                .published_output(event.handle, fence, now_ns)
                                .unwrap();
                        } else if event.finished {
                            completions.insert(event.handle, now_ns);
                        }
                    }
                } else {
                    now_ns = (next_arrival_idx as u64) * 40 * MS;
                }
            }
            let ordered: Vec<u64> = handles.iter().map(|h| completions[h]).collect();
            assert_eq!(ordered.len(), 6);
            assert!(ordered.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn cold_start_discovery_and_funded_refresh_update_cost_table() {
        let catalog = make_catalog(2, &[(512, 512, 1024)], &[1], 1, 50);
        let policy = DiffusionPolicyConfig {
            estimate_ttl_ns: 200 * MS,
            ..DiffusionPolicyConfig::default()
        };
        let mut scheduler = DiffusionScheduler::new(catalog, policy).unwrap();
        let spec = DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps: 2,
            vision_patches: Vec::new(),
        };
        scheduler.admit(spec.clone(), 0).unwrap();

        // First launch of each stage is Discovery (unmeasured duration == 0) and
        // must be isolated with empty-queue and trailing barriers.
        let p_enc = scheduler.plan(0).unwrap();
        assert_eq!(p_enc.origin, TimingOrigin::Discovery);
        assert_eq!(p_enc.duration_ns, 0);
        assert!(p_enc.step.requires_empty_queue && p_enc.step.blocks_following);
        scheduler.commit(&p_enc, Fence(1), 0).unwrap();
        assert!(scheduler.plan(0).is_none());
        scheduler
            .complete(
                Fence(1),
                &ok_records(2, &p_enc.step, Fence(1)),
                gpu_timing(80 * MS, false),
                80 * MS,
            )
            .unwrap();
        assert!(scheduler.is_cost_fresh(p_enc.cost_key()));

        let p_d0 = scheduler.plan(80 * MS).unwrap();
        assert_eq!(p_d0.origin, TimingOrigin::Discovery);
        assert!(p_d0.step.requires_empty_queue && p_d0.step.blocks_following);
        scheduler.commit(&p_d0, Fence(2), 80 * MS).unwrap();
        // Discovery denoise must block a second duplicate Discovery frame from pipelining.
        assert!(scheduler.plan(80 * MS).is_none());
        scheduler
            .complete(
                Fence(2),
                &ok_records(2, &p_d0.step, Fence(2)),
                gpu_timing(50 * MS, false),
                130 * MS,
            )
            .unwrap();

        // Second denoise step uses the measured duration with Ordinary origin.
        let p_d1 = scheduler.plan(130 * MS).unwrap();
        assert_eq!(p_d1.origin, TimingOrigin::Ordinary);
        assert_eq!(p_d1.duration_ns, 50 * MS);
        scheduler.commit(&p_d1, Fence(3), 130 * MS).unwrap();
        scheduler
            .complete(
                Fence(3),
                &ok_records(2, &p_d1.step, Fence(3)),
                gpu_timing(50 * MS, false),
                180 * MS,
            )
            .unwrap();

        let p_dec = scheduler.plan(180 * MS).unwrap();
        assert_eq!(p_dec.origin, TimingOrigin::Discovery);
        scheduler.commit(&p_dec, Fence(4), 180 * MS).unwrap();
        scheduler
            .complete(
                Fence(4),
                &ok_records(2, &p_dec.step, Fence(4)),
                gpu_timing(100 * MS, false),
                280 * MS,
            )
            .unwrap();

        // Accrue refresh credit via an ordinary step and advance past TTL.
        // A stale ordinary winner refreshes for free (Ordinary + exclusive barrier)
        // without consuming refresh credit.
        let mut t = 280 * MS;
        scheduler.admit(spec.clone(), t).unwrap();
        let p = scheduler.plan(t).unwrap();
        scheduler.commit(&p, Fence(5), t).unwrap();
        t += 3_000 * MS;
        scheduler
            .complete(
                Fence(5),
                &ok_records(2, &p.step, Fence(5)),
                gpu_timing(3_000 * MS, false),
                t,
            )
            .unwrap();
        assert!(!scheduler.stale_cost_keys().is_empty());
        let credit_before = scheduler.0.refresh.credit_ns;
        let p_stale_ordinary = scheduler.plan(t).unwrap();
        assert_eq!(p_stale_ordinary.origin, TimingOrigin::Ordinary);
        assert!(
            p_stale_ordinary.step.requires_empty_queue
                && p_stale_ordinary.step.blocks_following
        );
        scheduler.commit(&p_stale_ordinary, Fence(6), t).unwrap();
        assert!(scheduler.0.refresh.credit_ns >= credit_before);
        t += 50 * MS;
        scheduler
            .complete(
                Fence(6),
                &ok_records(2, &p_stale_ordinary.step, Fence(6)),
                gpu_timing(50 * MS, false),
                t,
            )
            .unwrap();

        // With two batch shapes &[1, 2], a stale non-winning shape triggers a funded Refresh probe.
        let catalog2 = make_catalog(2, &[(512, 512, 1024)], &[1, 2], 1, 50);
        let mut sched2 = DiffusionScheduler::new(catalog2, policy).unwrap();
        seed_costs(&mut sched2, 80, &[(1, 50), (2, 60)], 100);
        let spec3 = DiffusionRequestSpec {
            total_steps: 3,
            ..spec
        };
        sched2.admit(spec3.clone(), 0).unwrap();
        sched2.admit(spec3, 0).unwrap();
        // Encode both requests within TTL so both reach Denoise with fresh costs.
        let mut fence = 1u64;
        let mut now = 0u64;
        for _ in 0..2 {
            let pe = sched2.plan(now).unwrap();
            assert_eq!(pe.step.kind, GraphKind::DiffusionEncode);
            sched2.commit(&pe, Fence(fence), now).unwrap();
            now += 80 * MS;
            sched2
                .complete(
                    Fence(fence),
                    &ok_records(2, &pe.step, Fence(fence)),
                    gpu_timing(80 * MS, false),
                    now,
                )
                .unwrap();
            fence += 1;
        }
        // Run one ordinary b2 denoise step that keeps b2 fresh at 60 ms while aging b1 past TTL.
        let pb2 = sched2.plan(now).unwrap();
        assert_eq!(pb2.step.kind, GraphKind::DiffusionDenoise);
        assert_eq!(pb2.cost_key().batch, 2);
        sched2.commit(&pb2, Fence(fence), now).unwrap();
        now += 250 * MS;
        sched2
            .complete(
                Fence(fence),
                &ok_records(2, &pb2.step, Fence(fence)),
                gpu_timing(60 * MS, false),
                now,
            )
            .unwrap();
        fence += 1;
        // Now denoise_b2 is fresh and winning (60 ms for 2 lanes), while denoise_b1 is stale;
        // with refresh credit ready, refresh probes the non-winning stale shape (b1).
        sched2.0.refresh.credit_ns = (5 * MS) as f64;
        let p_refresh = sched2.plan(now).unwrap();
        assert_eq!(p_refresh.origin, TimingOrigin::Refresh);
        assert_eq!(p_refresh.cost_key().batch, 1);
        assert!(p_refresh.step.requires_empty_queue && p_refresh.step.blocks_following);
        sched2.commit(&p_refresh, Fence(fence), now).unwrap();
    }

    #[test]
    fn denoise_with_output_bindings_requires_empty_queue_and_blocks_following() {
        let mut catalog = make_catalog(2, &[(512, 512, 1024)], &[1], 1, 10);
        catalog.denoise_graphs[0].has_output_bindings = true;
        let mut scheduler =
            DiffusionScheduler::new(catalog, DiffusionPolicyConfig::throughput()).unwrap();
        seed_costs(&mut scheduler, 80, &[(1, 50)], 100);
        let spec = DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps: 4,
            vision_patches: Vec::new(),
        };
        scheduler.admit(spec, 0).unwrap();
        let p_enc = scheduler.plan(0).unwrap();
        scheduler.commit(&p_enc, Fence(1), 0).unwrap();
        scheduler
            .complete(
                Fence(1),
                &ok_records(2, &p_enc.step, Fence(1)),
                gpu_timing(80 * MS, false),
                80 * MS,
            )
            .unwrap();

        let p_d0 = scheduler.plan(80 * MS).unwrap();
        assert_eq!(p_d0.step.kind, GraphKind::DiffusionDenoise);
        assert!(p_d0.step.requires_empty_queue && p_d0.step.blocks_following);
        scheduler.commit(&p_d0, Fence(2), 80 * MS).unwrap();
        // Must not pipeline a second denoise frame while output_bindings denoise is in flight.
        assert!(scheduler.plan(80 * MS).is_none());
    }

    #[test]
    fn admit_diffusion_returns_typed_admission_errors() {
        let catalog = make_catalog(1, &[(512, 512, 1024)], &[1], 2, 10);
        let mut scheduler =
            DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        let bad_res = scheduler.admit(
            DiffusionRequestSpec {
                resolution_index: 9,
                prompt_tokens: 16,
                total_steps: 4,
                vision_patches: Vec::new(),
            },
            0,
        );
        assert!(matches!(
            bad_res.unwrap_err(),
            crate::Error::Admission(crate::AdmissionError::Invalid(_))
        ));
        let bad_steps = scheduler.admit(
            DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 1,
                vision_patches: Vec::new(),
            },
            0,
        );
        assert!(matches!(
            bad_steps.unwrap_err(),
            crate::Error::Admission(crate::AdmissionError::Invalid(_))
        ));
        let bad_prompt = scheduler.admit(
            DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 9999,
                total_steps: 4,
                vision_patches: Vec::new(),
            },
            0,
        );
        assert!(matches!(
            bad_prompt.unwrap_err(),
            crate::Error::Admission(crate::AdmissionError::Invalid(_))
        ));
        let ok_spec = DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps: 4,
            vision_patches: Vec::new(),
        };
        scheduler.admit(ok_spec.clone(), 0).unwrap();
        let cap_err = scheduler.admit(ok_spec, 0);
        assert!(matches!(
            cap_err.unwrap_err(),
            crate::Error::Admission(crate::AdmissionError::Capacity(_))
        ));
    }

    #[test]
    fn admitted_lanes_reserve_row_zero_and_assign_one_based_state_rows() {
        for rows_per_request in [1usize, 2] {
            let catalog = make_catalog(2, &[(512, 512, 1024)], &[1, 2], 1, 10)
                .with_state_rows_per_request(rows_per_request)
                .unwrap();
            let mut scheduler =
                DiffusionScheduler::new(catalog, DiffusionPolicyConfig::throughput()).unwrap();
            seed_costs(&mut scheduler, 80, &[(1, 50), (2, 60)], 100);
            let spec = DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: Vec::new(),
            };
            let h0 = scheduler.admit(spec.clone(), 0).unwrap();
            let h1 = scheduler.admit(spec, 0).unwrap();
            assert_eq!(h0.slot, 0);
            assert_eq!(h1.slot, 1);

            let mut now_ns = 0u64;
            let mut next_fence = 1u64;
            let mut seen_slots = 0u64;
            while let Some(plan) = scheduler.plan(now_ns) {
                for lane in &plan.step.lanes {
                    assert!(
                        lane.state_row >= 1,
                        "live diffusion lane must never target null sentinel row 0"
                    );
                    assert_eq!(lane.state_row, 1 + lane.slot * rows_per_request);
                    seen_slots |= 1u64 << lane.slot;
                }
                let fence = Fence(next_fence);
                next_fence += 1;
                let dur = plan.duration_ns.max(50 * MS);
                scheduler.commit(&plan, fence, now_ns).unwrap();
                now_ns += dur;
                let records = ok_records(scheduler.catalog().state_rows, &plan.step, fence);
                let events = scheduler
                    .complete(fence, &records, gpu_timing(dur, false), now_ns)
                    .unwrap();
                for event in events {
                    if event.kind == GraphKind::DiffusionDenoise && !event.cancelled && !event.failed {
                        scheduler.published_output(event.handle, fence, now_ns).unwrap();
                    }
                }
            }
            assert_eq!(seen_slots, 0b11);
        }
    }

    #[test]
    fn policy_validation_rejects_invalid_values_and_accepts_presets() {
        let balanced = DiffusionPolicyConfig::default();
        let throughput = DiffusionPolicyConfig::throughput();
        assert!(balanced.validate().is_ok());
        assert!(throughput.validate().is_ok());
        assert!(balanced.delivery_fairness > 0.0);
        assert!(balanced.step_age_price > 0.0);
        assert_eq!(throughput.delivery_fairness, 0.0);
        assert_eq!(throughput.step_age_price, 0.0);
        assert!(throughput.fairness > 0.0);
        for invalid in [
            DiffusionPolicyConfig {
                job_value: 0.0,
                ..Default::default()
            },
            DiffusionPolicyConfig {
                fairness: -1.0,
                ..Default::default()
            },
            DiffusionPolicyConfig {
                delivery_fairness: -0.1,
                ..Default::default()
            },
            DiffusionPolicyConfig {
                step_age_price: f64::INFINITY,
                ..Default::default()
            },
            DiffusionPolicyConfig {
                adaptation_ms: f64::NAN,
                ..Default::default()
            },
            DiffusionPolicyConfig {
                estimate_ttl_ns: 0,
                ..Default::default()
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};
    use std::collections::{HashSet, VecDeque};

    type Projection = [u64; 37];
    type Action = [u64; 3];

    const MAX_SUBMISSIONS: u64 = 6;
    const MAX_GENERATION: u64 = 2;
    const MAX_STEPS: u32 = 2;
    const MAX_DEPTH: usize = 10;

    const NO_SLOT: u64 = 2;

    #[derive(Clone)]
    struct HwQueueEntry {
        fence: Fence,
        gpu_done: bool,
    }

    struct Fixture {
        scheduler: DiffusionScheduler,
        hw_queue: VecDeque<HwQueueEntry>,
        last_plan: Option<DiffusionPlan>,
        now_ns: u64,
    }

    fn make_two_slot_catalog() -> DiffusionCatalog {
        use crate::execution::{BufferDescriptor, Dtype, OutputReadback};
        use crate::model::{
            VisionCapabilities,
            contract::{
                CacheContract, FrontendContract, GraphContract, GraphOperation, IterationBounds,
                OutputBinding, OutputKind, PreparedContract,
            },
        };

        let rgb_bytes = 512 * 512 * 3;
        let graphs = vec![
            GraphDescriptor {
                grammar_delivery: false,
                name: "encode_b1".into(),
                kind: GraphKind::DiffusionEncode,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 128,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "denoise_b1".into(),
                kind: GraphKind::DiffusionDenoise,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 1024,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "denoise_b2".into(),
                kind: GraphKind::DiffusionDenoise,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 2,
                token_capacity: 1024,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "decode_b1".into(),
                kind: GraphKind::DiffusionDecode,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 1024,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![OutputReadback {
                    buffer_name: "rgb_out".into(),
                    rank_zero_only: true,
                }],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
        ];
        let contract = PreparedContract {
            version: 3,
            vocabulary: 0,
            input_vocabulary: 1024,
            vision: VisionCapabilities::disabled(),
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: vec![
                GraphContract {
                    graph: "encode_b1".into(),
                    kind: GraphOperation::DiffusionEncode,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "denoise_b1".into(),
                    kind: GraphOperation::DiffusionDenoise,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "denoise_b2".into(),
                    kind: GraphOperation::DiffusionDenoise,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "decode_b1".into(),
                    kind: GraphOperation::DiffusionDecode,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![OutputBinding {
                        buffer: "rgb_out".into(),
                        kind: OutputKind::ImageRgbU8,
                        rate_hz: 0,
                        default_variant: true,
                    }],
                },
            ],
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
            iteration_bounds: Some(IterationBounds {
                default_steps: 2,
                min_steps: 1,
                max_steps: MAX_STEPS,
            }),
            audio_input: Default::default(),
        };
        let manifest = ExecutionManifest {
            grammar_delivery: None,
            engram: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: 8,
            context: 0,
            device: 0,
            max_active: 2,
            input_frame_bytes: 4096,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![BufferDescriptor {
                name: "rgb_out".into(),
                address: 0x10_0000,
                nbytes: rgb_bytes,
                dtype: Dtype::Uint8,
                shape: vec![1, 512, 512, 3],
                strides: vec![rgb_bytes, 512 * 3, 3, 1],
            }],
            graphs,
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };
        DiffusionCatalog::from_contract(&manifest, &contract).unwrap()
    }

    fn stage_code(phase: DiffusionPhase) -> u64 {
        match phase {
            DiffusionPhase::Vision => 0,
            DiffusionPhase::Encode => 1,
            DiffusionPhase::Denoise => 2,
            DiffusionPhase::Decode => 3,
        }
    }

    fn kind_code(kind: GraphKind) -> u64 {
        match kind {
            GraphKind::DiffusionEncode => 1,
            GraphKind::DiffusionDenoise => 2,
            GraphKind::DiffusionDecode => 3,
            _ => unreachable!(),
        }
    }

    impl Fixture {
        fn new() -> Self {
            let catalog = make_two_slot_catalog();
            let mut scheduler =
                DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
            let cat = scheduler.catalog().clone();
            scheduler.set_measured_cost(cat.encode_graphs[0].cost_key(), 80_000_000);
            scheduler.set_measured_cost(cat.denoise_graphs[0].cost_key(), 50_000_000);
            scheduler.set_measured_cost(cat.denoise_graphs[1].cost_key(), 60_000_000);
            scheduler.set_measured_cost(cat.decode_graphs[0].cost_key(), 100_000_000);
            Self {
                scheduler,
                hw_queue: VecDeque::new(),
                last_plan: None,
                now_ns: 0,
            }
        }

        fn completion_records(&self, fence: Fence) -> Vec<CompletionRecord> {
            let sub = self.scheduler.0.submissions[&fence].as_diffusion().unwrap();
            let mut records = vec![CompletionRecord::default(); 2];
            for lane in &sub.step.lanes {
                records[lane.slot] = CompletionRecord {
                    generation: lane.generation as i64,
                    submission_sequence: fence.0 as i64,
                    status: 1,
                    ..Default::default()
                };
            }
            records
        }

        fn projection(&self) -> Projection {
            let s = &self.scheduler.0;
            let diff = s.diffusion.as_ref().unwrap();
            let mut v = [0u64; 37];
            v[0] = s.submitted.0;
            v[1] = s.completed.0;
            for (slot_idx, slot) in s.slots.iter().enumerate() {
                v[4 + slot_idx] = slot.generation;
                if let Some(req) = &slot.diffusion {
                    v[2 + slot_idx] = 1;
                    v[6 + slot_idx] = req.last_use.0;
                    v[8 + slot_idx] = stage_code(req.phase);
                    v[10 + slot_idx] = u64::from(req.completed_steps);
                    v[12 + slot_idx] = u64::from(req.scheduled_steps);
                    v[14 + slot_idx] = u64::from(req.spec.total_steps);
                } else if let Some(ret) = &slot.retiring_diffusion {
                    v[2 + slot_idx] = 2;
                    v[6 + slot_idx] = ret.through.0;
                    v[8 + slot_idx] = stage_code(ret.phase);
                    v[10 + slot_idx] = u64::from(ret.completed_steps);
                    v[12 + slot_idx] = u64::from(ret.scheduled_steps);
                    v[14 + slot_idx] = u64::from(ret.total_steps);
                }
            }
            for parity in 0..2 {
                v[16 + parity] = diff.frame_owner[parity].map_or(0, |f| f.0);
            }
            if let Some(owner) = diff.rgb_buf_owner {
                v[18] = owner.slot as u64;
                v[19] = owner.fence.0;
                v[20] = owner.generation;
            } else {
                v[18] = NO_SLOT;
                v[19] = 0;
                v[20] = 0;
            }

            for (idx, ((fence, raw_sub), hw)) in
                s.submissions.iter().zip(self.hw_queue.iter()).enumerate()
            {
                let sub = raw_sub.as_diffusion().unwrap();
                assert!(idx < 2);
                assert_eq!(*fence, hw.fence);
                let base = 21 + idx * 8;
                v[base] = fence.0;
                v[base + 1] = kind_code(sub.step.kind);
                let mut mask = 0u64;
                for lane in &sub.step.lanes {
                    mask |= 1u64 << lane.slot;
                    v[base + 5 + lane.slot] = u64::from(lane.step_index);
                }
                v[base + 2] = mask;
                v[base + 3] = u64::from(sub.step.blocks_following);
                v[base + 4] = fence.0 % 2;
                v[base + 7] = u64::from(hw.gpu_done);
            }
            v
        }

        fn state_key(&self) -> Projection {
            self.projection()
        }

        fn assert_ownership(&self) {
            let s = &self.scheduler.0;
            let diff = s.diffusion.as_ref().unwrap();
            assert_eq!(s.submissions.len(), self.hw_queue.len());
            for (fence, raw_sub) in &s.submissions {
                let sub = raw_sub.as_diffusion().unwrap();
                let parity = (fence.0 as usize) % 2;
                assert_eq!(diff.frame_owner[parity], Some(*fence));
                for lane in &sub.step.lanes {
                    let slot = &s.slots[lane.slot];
                    assert_eq!(slot.generation, lane.generation);
                    assert!(
                        slot.diffusion
                            .as_ref()
                            .is_some_and(|r| r.handle == lane.handle && r.last_use >= *fence)
                            || slot
                                .retiring_diffusion
                                .as_ref()
                                .is_some_and(|r| r.handle == lane.handle && r.through >= *fence),
                        "queued lane lost slot ownership before completion"
                    );
                }
            }
            if let Some(owner) = diff.rgb_buf_owner {
                let slot = &s.slots[owner.slot];
                assert!(slot.diffusion.is_some() || slot.retiring_diffusion.is_some());
                assert_eq!(slot.generation, owner.generation);
            }
        }

        fn actions(&self) -> Vec<Action> {
            let s = &self.scheduler.0;
            let diff = s.diffusion.as_ref().unwrap();
            let mut actions = Vec::new();
            actions.push([8, 0, 0]);

            // Admit into the first free slot that still has generation budget.
            if let Some(slot_idx) = s.slots.iter().enumerate().find_map(|(idx, slot)| {
                (slot.diffusion.is_none()
                    && slot.retiring_diffusion.is_none()
                    && diff.rgb_buf_owner.is_none_or(|o| o.slot != idx))
                .then_some(idx)
            }) {
                if s.slots[slot_idx].generation < MAX_GENERATION {
                    for steps in 1..=MAX_STEPS {
                        actions.push([1, slot_idx as u64, u64::from(steps)]);
                    }
                }
            }

            // Plan and commit next graph launch if within submission budget.
            if s.submitted.0 < MAX_SUBMISSIONS
                && let Some(plan) = self.scheduler.plan(self.now_ns)
            {
                match plan.step.kind {
                    GraphKind::DiffusionEncode => {
                        actions.push([2, plan.step.lanes[0].slot as u64, 0]);
                    }
                    GraphKind::DiffusionDenoise => {
                        let mask = plan
                            .step
                            .lanes
                            .iter()
                            .fold(0u64, |acc, l| acc | (1u64 << l.slot));
                        actions.push([3, mask, 0]);
                    }
                    GraphKind::DiffusionDecode => {
                        actions.push([4, plan.step.lanes[0].slot as u64, 0]);
                    }
                    _ => unreachable!(),
                }
            }

            // GpuProduce: earliest unfinished queued frame completes on GPU.
            if self.hw_queue.iter().any(|hw| !hw.gpu_done) {
                actions.push([5, 0, 0]);
            }

            // Complete: oldest frame finishes once GPU compute (and synchronous
            // output-binding readback for Decode) is done.
            if let Some((&fence, _)) = s.submissions.first_key_value() {
                let head_hw = self.hw_queue.front().unwrap();
                assert_eq!(head_hw.fence, fence);
                if head_hw.gpu_done {
                    actions.push([6, 0, 0]);
                }
            }

            // Cancel any live slot.
            for (idx, slot) in s.slots.iter().enumerate() {
                if slot.diffusion.is_some() {
                    actions.push([7, idx as u64, 0]);
                }
            }

            // ConfirmedDrain whenever anything is active, retiring, or queued.
            if self.scheduler.has_active_or_queued() {
                actions.push([9, 0, 0]);
            }

            actions
        }

        fn apply(&mut self, action: Action) {
            let before = self.state_key();
            match action[0] {
                1 => {
                    let slot = action[1] as usize;
                    let steps = action[2] as u32;
                    let handle = self
                        .scheduler
                        .admit(
                            DiffusionRequestSpec {
                                resolution_index: 0,
                                prompt_tokens: 16,
                                total_steps: steps,
                                vision_patches: Vec::new(),
                            },
                            self.now_ns,
                        )
                        .unwrap();
                    assert_eq!(handle.slot as usize, slot);
                }
                2 | 3 | 4 => {
                    let plan = self.scheduler.plan(self.now_ns).unwrap();
                    let fence = Fence(self.scheduler.submitted_fence().0 + 1);
                    self.scheduler.commit(&plan, fence, self.now_ns).unwrap();
                    self.hw_queue.push_back(HwQueueEntry {
                        fence,
                        gpu_done: false,
                    });
                    self.last_plan = Some(plan);
                }
                5 => {
                    let pos = self
                        .hw_queue
                        .iter()
                        .position(|hw| !hw.gpu_done)
                        .expect("gpu_produce requires an unfinished queued frame");
                    self.hw_queue[pos].gpu_done = true;
                }
                6 => {
                    let (&fence, _) = self.scheduler.0.submissions.first_key_value().unwrap();
                    let records = self.completion_records(fence);
                    self.now_ns += 1_000_000;
                    let events = self
                        .scheduler
                        .complete(fence, &records, ExecutionTiming::default(), self.now_ns)
                        .unwrap();
                    for event in events {
                        if event.kind == GraphKind::DiffusionDenoise
                            && !event.cancelled
                            && !event.failed
                        {
                            self.scheduler
                                .published_output(event.handle, fence, self.now_ns)
                                .unwrap();
                        }
                    }
                    let popped = self.hw_queue.pop_front().unwrap();
                    assert_eq!(popped.fence, fence);
                }
                7 => {
                    let slot = action[1] as usize;
                    let handle = self.scheduler.0.slots[slot]
                        .diffusion
                        .as_ref()
                        .unwrap()
                        .handle;
                    assert!(self.scheduler.cancel(handle));
                }
                8 => {
                    assert!(
                        self.scheduler.release_after_shutdown(false).is_err(),
                        "unconfirmed drain accepted resource release"
                    );
                    assert_eq!(self.state_key(), before, "unconfirmed drain mutated state");
                }
                9 => {
                    self.scheduler.release_after_shutdown(true).unwrap();
                    self.hw_queue.clear();
                }
                _ => unreachable!(),
            }
            self.assert_ownership();
        }
    }

    #[derive(Default, Debug)]
    struct Coverage {
        admitted: bool,
        committed_encode: bool,
        committed_denoise_b1: bool,
        committed_denoise_b2: bool,
        two_frame_pipelined: bool,
        trailing_barrier_chained: bool,
        committed_decode: bool,
        gpu_produced: bool,
        completed: bool,
        cancelled_idle: bool,
        cancelled_in_flight: bool,
        unconfirmed_drain: bool,
        confirmed_drain: bool,
        rejected_out_of_order: bool,
        rejected_stale_generation: bool,
        rejected_duplicate_completion: bool,
        rejected_full_or_barrier_commit: bool,
    }

    fn check_rejections(fixture: &mut Fixture, coverage: &mut Coverage) {
        let before = fixture.state_key();
        if let Some(plan) = &fixture.last_plan {
            let full = fixture.scheduler.0.submissions.len() >= 2;
            let blocked = fixture
                .scheduler
                .0
                .submissions
                .values()
                .any(|sub| sub.blocks_following);
            if full || blocked {
                let next_fence = Fence(fixture.scheduler.submitted_fence().0 + 1);
                assert!(
                    fixture
                        .scheduler
                        .commit(plan, next_fence, fixture.now_ns)
                        .is_err(),
                    "commit bypassed window or barrier guard"
                );
                coverage.rejected_full_or_barrier_commit = true;
            }
        }
        if fixture.scheduler.0.submissions.len() == 2 {
            let second_fence = *fixture.scheduler.0.submissions.last_key_value().unwrap().0;
            let records = fixture.completion_records(second_fence);
            assert!(
                fixture
                    .scheduler
                    .complete(
                        second_fence,
                        &records,
                        ExecutionTiming::default(),
                        fixture.now_ns
                    )
                    .is_err(),
                "out-of-order completion accepted"
            );
            coverage.rejected_out_of_order = true;
        }
        if let Some((&fence, _)) = fixture.scheduler.0.submissions.first_key_value() {
            let mut records = fixture.completion_records(fence);
            if let Some(rec) = records.iter_mut().find(|r| r.status != 0) {
                rec.generation += 1;
                assert!(
                    fixture
                        .scheduler
                        .complete(fence, &records, ExecutionTiming::default(), fixture.now_ns)
                        .is_err(),
                    "stale generation completion accepted"
                );
                coverage.rejected_stale_generation = true;
            }
        }
        if fixture.scheduler.completed_fence().0 > 0 {
            let empty = vec![CompletionRecord::default(); 2];
            assert!(
                fixture
                    .scheduler
                    .complete(
                        fixture.scheduler.completed_fence(),
                        &empty,
                        ExecutionTiming::default(),
                        fixture.now_ns
                    )
                    .is_err(),
                "duplicate completion accepted"
            );
            coverage.rejected_duplicate_completion = true;
        }
        assert_eq!(
            fixture.state_key(),
            before,
            "rejected operation mutated scheduler state"
        );
    }

    #[test]
    fn diffusion_scheduler_matches_lifecycle_model() {
        let mut visited: HashSet<Projection> = HashSet::new();
        let mut edges: HashSet<(Projection, Action, Projection)> = HashSet::new();
        let mut queue: VecDeque<Vec<Action>> = VecDeque::new();
        let mut coverage = Coverage::default();

        let root = Fixture::new();
        visited.insert(root.state_key());
        queue.push_back(Vec::new());

        while let Some(path) = queue.pop_front() {
            let mut base = Fixture::new();
            for &step in &path {
                base.apply(step);
            }
            check_rejections(&mut base, &mut coverage);
            let before = base.projection();
            let actions = base.actions();

            for action in actions {
                let mut next = Fixture::new();
                for &step in &path {
                    next.apply(step);
                }
                let was_two_pending_before = next.scheduler.0.submissions.len() == 1;
                let cancel_slot_waiting = action[0] == 7
                    && next.scheduler.0.slots[action[1] as usize]
                        .diffusion
                        .as_ref()
                        .is_some_and(|r| r.last_use > next.scheduler.completed_fence());

                next.apply(action);
                let after = next.projection();

                match action[0] {
                    1 => coverage.admitted = true,
                    2 => coverage.committed_encode = true,
                    3 => {
                        if action[1] == 3 {
                            coverage.committed_denoise_b2 = true;
                        } else {
                            coverage.committed_denoise_b1 = true;
                        }
                        if was_two_pending_before {
                            coverage.two_frame_pipelined = true;
                            if next
                                .scheduler
                                .0
                                .submissions
                                .values()
                                .last()
                                .is_some_and(|sub| sub.blocks_following)
                            {
                                coverage.trailing_barrier_chained = true;
                            }
                        }
                    }
                    4 => coverage.committed_decode = true,
                    5 => coverage.gpu_produced = true,
                    6 => coverage.completed = true,
                    7 => {
                        if !cancel_slot_waiting {
                            coverage.cancelled_idle = true;
                        } else {
                            coverage.cancelled_in_flight = true;
                        }
                    }
                    8 => coverage.unconfirmed_drain = true,
                    9 => coverage.confirmed_drain = true,
                    _ => unreachable!(),
                }

                if edges.insert((before, action, after)) {
                    println!(
                        "DIFFUSION_LIFECYCLE_EDGE [{:?},{:?},{:?}]",
                        before, action, after
                    );
                }
                if path.len() < MAX_DEPTH && visited.insert(after) {
                    let mut next_path = path.clone();
                    next_path.push(action);
                    queue.push_back(next_path);
                }
            }
        }

        assert!(coverage.admitted, "missing admit coverage: {coverage:?}");
        assert!(
            coverage.committed_encode,
            "missing encode commit coverage: {coverage:?}"
        );
        assert!(
            coverage.committed_denoise_b1,
            "missing B=1 denoise commit coverage: {coverage:?}"
        );
        assert!(
            coverage.committed_denoise_b2,
            "missing B=2 denoise commit coverage: {coverage:?}"
        );
        assert!(
            coverage.two_frame_pipelined,
            "missing two-frame pipeline coverage: {coverage:?}"
        );
        assert!(
            coverage.trailing_barrier_chained,
            "missing trailing-barrier chaining coverage: {coverage:?}"
        );
        assert!(
            coverage.committed_decode,
            "missing decode commit coverage: {coverage:?}"
        );
        assert!(
            coverage.gpu_produced,
            "missing GpuProduce coverage: {coverage:?}"
        );
        assert!(coverage.completed, "missing Complete coverage: {coverage:?}");
        assert!(
            coverage.cancelled_idle,
            "missing idle cancel coverage: {coverage:?}"
        );
        assert!(
            coverage.cancelled_in_flight,
            "missing in-flight cancel coverage: {coverage:?}"
        );
        assert!(
            coverage.unconfirmed_drain,
            "missing unconfirmed drain coverage: {coverage:?}"
        );
        assert!(
            coverage.confirmed_drain,
            "missing confirmed drain coverage: {coverage:?}"
        );
        assert!(
            coverage.rejected_out_of_order,
            "missing out-of-order rejection coverage: {coverage:?}"
        );
        assert!(
            coverage.rejected_stale_generation,
            "missing stale-generation rejection coverage: {coverage:?}"
        );
        assert!(
            coverage.rejected_duplicate_completion,
            "missing duplicate-completion rejection coverage: {coverage:?}"
        );
        assert!(
            coverage.rejected_full_or_barrier_commit,
            "missing full-window/barrier rejection coverage: {coverage:?}"
        );
    }
}

#[cfg(test)]
mod omni_tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};
    use crate::scheduler::{PolicyConfig, RequestPhase, RequestSpec, UnifiedPlan};

    const MS: u64 = 1_000_000;

    fn gpu_timing(ns: u64, queued: bool) -> ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        ExecutionTiming {
            gpu_ns,
            wall_ns: ns,
            queued,
            readiness: None,
            grammar_wait_ns: None,
        }
    }

    fn omni_scheduler(
        max_active: usize,
        text_policy: PolicyConfig,
        diff_policy: DiffusionPolicyConfig,
    ) -> RequestScheduler {
        let limits = SchedulerLimits {
            max_active,
            request_slots: max_active.next_power_of_two(),
            max_sequence_tokens: 512,
            prefill_chunk_size: 64,
            pages: 64,
            snapshots: 16,
        };
        let capabilities = SchedulerCapabilities {
            page_tokens: 16,
            vocabulary: 256,
            completion_token_capacity: 1,
            state_rows_per_request: Some(1),
            draft_pages_per_request: 0,
            vision: VisionCapabilities::disabled(),
            completion_inputs: Vec::new(),
            async_grammar_graphs: vec![],
            speculative_allocations: Vec::new(),
            core_parameters: Vec::new(),
        };
        let mut graphs = Vec::new();
        for batch in [1usize, 2, 4] {
            if batch > limits.request_slots {
                continue;
            }
            for (kind, ns) in [
                (GraphKind::Init, MS),
                (GraphKind::Restore, MS),
                (GraphKind::Snapshot, MS),
                (GraphKind::Resume, 4 * MS),
                (GraphKind::Decode, 4 * MS),
            ] {
                graphs.push(GraphDescriptor {
                    grammar_delivery: false,
                    name: format!("{kind:?}_{batch}"),
                    kind,
                    batch_capacity: batch,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    confidence_width: 0,
                    draft_tokens: 0,
                    sampling_mode: SamplingMode::General,
                    estimated_duration_ns: ns,
                    handle: graphs.len() + 1,
                    input_bindings: Vec::new(),
                    tuned_bindings: Vec::new(),
                    output_bindings: Vec::new(),
                });
            }
        }
        graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "prefill_64".into(),
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            sampling_mode: SamplingMode::General,
            estimated_duration_ns: 12 * MS,
            handle: graphs.len() + 1,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });

        let catalog = super::tests::make_catalog(max_active, &[(512, 512, 1024)], &[1, 2], 1, 16);
        let mut scheduler = RequestScheduler::new([7u8; 32], limits, capabilities)
            .unwrap()
            .with_diffusion(catalog.clone(), diff_policy)
            .unwrap();
        scheduler.configure_policy(text_policy).unwrap();
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.set_measured_diffusion_cost(catalog.encode_graphs[0].cost_key(), 80 * MS);
        scheduler.set_measured_diffusion_cost(catalog.denoise_graphs[0].cost_key(), 200 * MS);
        if let Some(b2) = catalog.denoise_graphs.get(1) {
            scheduler.set_measured_diffusion_cost(b2.cost_key(), 260 * MS);
        }
        scheduler.set_measured_diffusion_cost(catalog.decode_graphs[0].cost_key(), 100 * MS);
        scheduler
    }

    fn text_spec(prompt_len: usize, max_new_tokens: u32) -> RequestSpec {
        RequestSpec {
            prompt: (0..prompt_len as u32).map(|i| i % 32).collect(),
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        }
    }

    fn diff_spec(total_steps: u32) -> DiffusionRequestSpec {
        DiffusionRequestSpec {
            resolution_index: 0,
            prompt_tokens: 16,
            total_steps,
            vision_patches: Vec::new(),
        }
    }

    fn text_records(
        scheduler: &RequestScheduler,
        step: &crate::scheduler::ScheduledStep,
        fence: Fence,
        slots: usize,
    ) -> Vec<CompletionRecord> {
        let mut records = vec![CompletionRecord::default(); slots];
        for lane in &step.lanes {
            let req = scheduler.request(lane.request).unwrap();
            let transfer = matches!(
                step.kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
            );
            let consumed = if transfer {
                req.consumed_tokens
            } else {
                lane.start_position + lane.tokens as u64
            };
            let generated = if transfer {
                req.generated_tokens
            } else if step.kind == GraphKind::Prefill {
                if consumed >= req.prompt_tokens as u64 {
                    1
                } else {
                    0
                }
            } else {
                req.generated_tokens + 1
            };
            let finished = !transfer && generated >= req.max_new_tokens;
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: consumed as i64,
                generated_tokens: generated as i64,
                token_id: if generated > req.generated_tokens { 5 } else { -1 },
                status: if finished { 2 } else { 1 },
                ..Default::default()
            };
        }
        records
    }

    fn diff_records(step: &DiffusionStep, fence: Fence, slots: usize) -> Vec<CompletionRecord> {
        let mut records = vec![CompletionRecord::default(); slots];
        for lane in &step.lanes {
            records[lane.slot] = CompletionRecord {
                generation: lane.generation as i64,
                submission_sequence: fence.0 as i64,
                status: 1,
                ..Default::default()
            };
        }
        records
    }

    #[test]
    fn unified_scheduler_shares_slot_pool_and_advances_generations_across_modalities() {
        let mut scheduler = omni_scheduler(
            2,
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
        );
        let text_h = scheduler.admit(text_spec(16, 4)).unwrap();
        let diff_h = scheduler.admit_diffusion(diff_spec(2)).unwrap();
        assert_ne!(text_h.slot, diff_h.slot);
        assert_eq!(text_h.generation, 1);
        assert_eq!(diff_h.generation, 1);
        assert_eq!(scheduler.free_slot_count(), 0);
        assert!(!scheduler.has_available_slot());
        assert_eq!(scheduler.stats().active_requests, 2);
        assert!(scheduler.admit(text_spec(16, 4)).is_err());
        assert!(scheduler.admit_diffusion(diff_spec(2)).is_err());

        // Cancel the text request on its physical slot, then reuse that exact slot for diffusion.
        scheduler.cancel(text_h).unwrap();
        assert_eq!(scheduler.free_slot_count(), 1);
        let diff_reused = scheduler.admit_diffusion(diff_spec(2)).unwrap();
        assert_eq!(diff_reused.slot, text_h.slot);
        assert_eq!(diff_reused.generation, 2);
        assert_eq!(scheduler.free_slot_count(), 0);

        // Cancel the first diffusion request, then reuse its physical slot for text.
        assert!(scheduler.cancel_diffusion(diff_h));
        assert_eq!(scheduler.free_slot_count(), 1);
        let text_reused = scheduler.admit(text_spec(16, 4)).unwrap();
        assert_eq!(text_reused.slot, diff_h.slot);
        assert_eq!(text_reused.generation, 2);
    }

    #[test]
    fn unified_scheduler_updates_cross_modality_service_price_and_interleaves_without_starvation() {
        for (text_policy, diff_policy) in [
            (PolicyConfig::default(), DiffusionPolicyConfig::default()),
            (PolicyConfig::throughput(), DiffusionPolicyConfig::throughput()),
        ] {
            let mut scheduler = omni_scheduler(2, text_policy, diff_policy);
            let text_h = scheduler.admit(text_spec(16, 120)).unwrap();
            let diff_h = scheduler.admit_diffusion(diff_spec(4)).unwrap();
            let slots = scheduler.limits.request_capacity();

            let mut fence = 0u64;
            let mut now_ns = 0u64;
            let mut text_decodes = 0usize;
            let mut diff_denoises = 0usize;
            let mut saw_text_price_rise_across_denoise = false;
            let mut saw_diff_price_rise_across_text = false;
            let mut modalities_order: Vec<GraphKind> = Vec::new();
            let mut text_done = false;
            let mut diff_done = false;

            for _ in 0..400 {
                if text_done && diff_done {
                    break;
                }
                scheduler.advance_to(now_ns).unwrap();
                let plan = scheduler
                    .plan_unified()
                    .expect("active omni requests must remain schedulable");
                fence += 1;
                let f = Fence(fence);
                match plan {
                    UnifiedPlan::Text(plan) => {
                        let kind = plan.kind;
                        let dur = match kind {
                            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot => MS,
                            GraphKind::Prefill => 12 * MS,
                            _ => 4 * MS,
                        };
                        let diff_price_before = scheduler.slots[diff_h.slot as usize]
                            .diffusion
                            .as_ref()
                            .and_then(|r| r.service.tokens)
                            .map(|p| p.log_price(1.0));
                        scheduler.commit(&plan, f).unwrap();
                        now_ns += dur;
                        scheduler.advance_to(now_ns).unwrap();
                        let recs = text_records(&scheduler, &plan, f, slots);
                        let tokens = scheduler
                            .complete(f, &recs, gpu_timing(dur, false))
                            .unwrap();
                        if !tokens.is_empty() {
                            scheduler.published_output(text_h, f).unwrap();
                        }
                        if kind == GraphKind::Decode {
                            text_decodes += 1;
                            modalities_order.push(kind);
                        }
                        if let (Some(before), Some(after)) = (
                            diff_price_before,
                            scheduler.slots[diff_h.slot as usize]
                                .diffusion
                                .as_ref()
                                .and_then(|r| r.service.tokens)
                                .map(|p| p.log_price(1.0)),
                        ) && after > before
                        {
                            saw_diff_price_rise_across_text = true;
                        }
                        if scheduler
                            .request(text_h)
                            .is_ok_and(|r| r.phase == RequestPhase::Finishing)
                        {
                            scheduler.finish(text_h).unwrap();
                            text_done = true;
                        }
                    }
                    UnifiedPlan::Diffusion(plan) => {
                        let kind = plan.step.kind;
                        let dur = match kind {
                            GraphKind::DiffusionEncode => 80 * MS,
                            GraphKind::DiffusionDenoise => 200 * MS,
                            GraphKind::DiffusionDecode => 100 * MS,
                            _ => unreachable!(),
                        };
                        let text_price_before = scheduler
                            .request(text_h)
                            .ok()
                            .and_then(|r| r.accounting().service.tokens)
                            .map(|p| p.log_price(1.0));
                        scheduler.commit_diffusion(&plan, f).unwrap();
                        now_ns += dur;
                        scheduler.advance_to(now_ns).unwrap();
                        let recs = diff_records(&plan.step, f, slots);
                        let events = scheduler
                            .complete_diffusion(f, &recs, gpu_timing(dur, false))
                            .unwrap();
                        for ev in &events {
                            if ev.kind == GraphKind::DiffusionDenoise && !ev.failed && !ev.cancelled
                            {
                                scheduler.published_diffusion_output(ev.handle, f).unwrap();
                                diff_denoises += 1;
                                modalities_order.push(kind);
                            }
                            if ev.kind == GraphKind::DiffusionDecode && ev.finished {
                                diff_done = true;
                            }
                        }
                        if kind == GraphKind::DiffusionDenoise
                            && let (Some(before), Some(after)) = (
                                text_price_before,
                                scheduler
                                    .request(text_h)
                                    .ok()
                                    .and_then(|r| r.accounting().service.tokens)
                                    .map(|p| p.log_price(1.0)),
                            )
                            && after > before
                        {
                            saw_text_price_rise_across_denoise = true;
                        }
                    }
                }
            }

            assert!(text_done && diff_done, "both modalities must complete");
            assert_eq!(diff_denoises, 4);
            assert!(text_decodes >= 19);
            assert!(
                saw_text_price_rise_across_denoise,
                "diffusion denoise GPU time must raise concurrent text service price"
            );
            assert!(
                saw_diff_price_rise_across_text,
                "text GPU time must raise concurrent diffusion service price"
            );
            let first_denoise = modalities_order
                .iter()
                .position(|&k| k == GraphKind::DiffusionDenoise)
                .unwrap();
            let last_denoise = modalities_order
                .iter()
                .rposition(|&k| k == GraphKind::DiffusionDenoise)
                .unwrap();
            let decodes_between_denoises = modalities_order[first_denoise..=last_denoise]
                .iter()
                .filter(|&&k| k == GraphKind::Decode)
                .count();
            assert!(
                decodes_between_denoises > 0,
                "text decode steps must interleave between coarse diffusion denoise steps: {modalities_order:?}"
            );
            scheduler.assert_idle().unwrap();
            assert!(!scheduler.resources_in_flight());
        }
    }

    #[test]
    fn unified_scheduler_output_buffer_exclusive_drains_and_blocks_both_modalities() {
        let mut scheduler = omni_scheduler(
            2,
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
        );
        let slots = scheduler.limits.request_capacity();
        let text_h = scheduler.admit(text_spec(16, 10)).unwrap();
        let mut fence = 0u64;
        let mut now_ns = 0u64;

        // Advance text request to active Decode phase.
        loop {
            let UnifiedPlan::Text(plan) = scheduler.plan_unified().unwrap() else {
                unreachable!()
            };
            if plan.kind == GraphKind::Decode {
                break;
            }
            fence += 1;
            let f = Fence(fence);
            scheduler.commit(&plan, f).unwrap();
            now_ns += 5 * MS;
            scheduler.advance_to(now_ns).unwrap();
            let recs = text_records(&scheduler, &plan, f, slots);
            let tokens = scheduler
                .complete(f, &recs, gpu_timing(5 * MS, false))
                .unwrap();
            if !tokens.is_empty() {
                scheduler.published_output(text_h, f).unwrap();
            }
        }

        // Admit a 1-step diffusion request and advance it directly to Decode readiness.
        let diff_h = scheduler.admit_diffusion(diff_spec(1)).unwrap();
        {
            let req = scheduler.slots[diff_h.slot as usize]
                .diffusion
                .as_mut()
                .unwrap();
            req.phase = DiffusionPhase::Decode;
            req.completed_steps = 1;
            req.scheduled_steps = 1;
        }

        // Commit 1 text Decode frame (non-barrier, frame 0 in flight).
        let text_decode_plan = scheduler.plan().unwrap();
        assert_eq!(text_decode_plan.kind, GraphKind::Decode);
        fence += 1;
        let f_text = Fence(fence);
        scheduler.commit(&text_decode_plan, f_text).unwrap();

        // While text frame 0 is in flight, terminal DiffusionDecode wins arbitration and
        // forces plan_unified() to return None so frame 0 drains instead of pipelining.
        assert!(
            scheduler.plan_unified().is_none(),
            "ready DiffusionDecode must drain in-flight text frame instead of pipelining frame 1"
        );

        // Complete text frame 0 so the shared queue empties.
        now_ns += 4 * MS;
        scheduler.advance_to(now_ns).unwrap();
        let recs = text_records(&scheduler, &text_decode_plan, f_text, slots);
        let tokens = scheduler
            .complete(f_text, &recs, gpu_timing(4 * MS, false))
            .unwrap();
        assert!(!tokens.is_empty());
        scheduler.published_output(text_h, f_text).unwrap();

        // Now plan_unified() selects exclusive DiffusionDecode.
        let UnifiedPlan::Diffusion(decode_plan) = scheduler.plan_unified().unwrap() else {
            panic!("expected DiffusionDecode after draining in-flight text frame");
        };
        assert_eq!(decode_plan.step.kind, GraphKind::DiffusionDecode);
        assert!(decode_plan.step.requires_empty_queue);
        assert!(decode_plan.step.blocks_following);

        // Commit DiffusionDecode: holds rgb_buf_owner and blocks BOTH text and diffusion.
        let stale_text_plan = scheduler.plan().unwrap();
        fence += 1;
        let f_dec = Fence(fence);
        scheduler.commit_diffusion(&decode_plan, f_dec).unwrap();
        assert!(
            scheduler
                .diffusion
                .as_ref()
                .unwrap()
                .rgb_buf_owner
                .is_some()
        );
        assert!(scheduler.plan_unified().is_none());
        assert!(scheduler.plan().is_none());
        assert!(
            scheduler.commit(&stale_text_plan, Fence(fence + 1)).is_err(),
            "OutputBufferExclusive DiffusionDecode must reject follow-on text commits"
        );
        assert!(
            scheduler
                .commit_diffusion(&decode_plan, Fence(fence + 1))
                .is_err(),
            "OutputBufferExclusive DiffusionDecode must reject follow-on diffusion commits"
        );

        // Completing DiffusionDecode clears rgb_buf_owner, frees the diffusion slot,
        // and immediately unblocks text Decode.
        now_ns += 100 * MS;
        scheduler.advance_to(now_ns).unwrap();
        let dec_recs = diff_records(&decode_plan.step, f_dec, slots);
        let events = scheduler
            .complete_diffusion(f_dec, &dec_recs, gpu_timing(100 * MS, false))
            .unwrap();
        assert_eq!(events.len(), 1);
        assert!(events[0].finished && !events[0].failed);
        assert!(
            scheduler
                .diffusion
                .as_ref()
                .unwrap()
                .rgb_buf_owner
                .is_none()
        );
        assert_eq!(scheduler.diffusion_active_count(), 0);
        assert_eq!(scheduler.free_slot_count(), 1);

        let next = scheduler.plan_unified().unwrap();
        assert!(
            matches!(next, UnifiedPlan::Text(ref plan) if plan.kind == GraphKind::Decode),
            "text Decode must resume immediately after DiffusionDecode readback completes"
        );
    }

    #[test]
    fn omni_diffusion_state_row_stride_matches_scheduler_execution_rows() {
        let limits = SchedulerLimits {
            request_slots: 2,
            max_active: 2,
            max_sequence_tokens: 256,
            prefill_chunk_size: 64,
            pages: 64,
            snapshots: 16,
        };
        let capabilities = SchedulerCapabilities {
            page_tokens: 16,
            vocabulary: 256,
            completion_token_capacity: 4,
            state_rows_per_request: Some(4),
            draft_pages_per_request: 0,
            vision: VisionCapabilities::disabled(),
            completion_inputs: Vec::new(),
            async_grammar_graphs: vec![],
            speculative_allocations: Vec::new(),
            core_parameters: Vec::new(),
        };
        let mismatched = super::tests::make_catalog(2, &[(512, 512, 1024)], &[1, 2], 1, 16);
        assert!(
            RequestScheduler::new([7u8; 32], limits, capabilities.clone())
                .unwrap()
                .with_diffusion(mismatched.clone(), DiffusionPolicyConfig::default())
                .is_err(),
            "mismatched diffusion state_rows_per_request must be rejected to prevent state-row aliasing"
        );

        let aligned = mismatched.with_state_rows_per_request(4).unwrap();
        assert_eq!(aligned.state_row_for_slot(0), 1);
        assert_eq!(aligned.state_row_for_slot(1), 5);
        let scheduler = RequestScheduler::new([7u8; 32], limits, capabilities)
            .unwrap()
            .with_diffusion(aligned, DiffusionPolicyConfig::default())
            .unwrap();
        assert_eq!(scheduler.diffusion_catalog().unwrap().state_rows_per_request, 4);
    }

    fn omni_vision_scheduler(max_active: usize, feature_slots: usize) -> RequestScheduler {
        use crate::execution::{BufferDescriptor, Dtype, OutputReadback};
        use crate::model::contract::{
            CacheContract, FrontendContract, GraphContract, GraphOperation, InputIndexing,
            IterationBounds, OutputBinding, OutputKind, PreparedContract, ValueBinding,
            ValueSource,
        };

        let slots = max_active.next_power_of_two();
        let limits = SchedulerLimits {
            max_active,
            request_slots: slots,
            max_sequence_tokens: 512,
            prefill_chunk_size: 64,
            pages: 64,
            snapshots: 16,
        };
        let vision = VisionCapabilities {
            feature_slots,
            features_per_request: 32,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![32, 64],
            patch_features: 0,
        };
        let capabilities = SchedulerCapabilities {
            page_tokens: 16,
            vocabulary: 256,
            completion_token_capacity: 1,
            state_rows_per_request: Some(1),
            draft_pages_per_request: 0,
            vision: vision.clone(),
            completion_inputs: Vec::new(),
            async_grammar_graphs: vec![],
            speculative_allocations: Vec::new(),
            core_parameters: Vec::new(),
        };

        let rgb_bytes = 512 * 512 * 3;
        let manifest_graphs = vec![
            GraphDescriptor {
                grammar_delivery: false,
                name: "encode_b1_512".into(),
                kind: GraphKind::DiffusionEncode,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 512,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "denoise_p1024_b1".into(),
                kind: GraphKind::DiffusionDenoise,
                sampling_mode: SamplingMode::General,
                handle: 2,
                batch_capacity: 1,
                token_capacity: 1024,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "decode_512x512".into(),
                kind: GraphKind::DiffusionDecode,
                sampling_mode: SamplingMode::General,
                handle: 3,
                batch_capacity: 1,
                token_capacity: 1024,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                output_bindings: vec![OutputReadback {
                    buffer_name: "rgb_out_0".into(),
                    rank_zero_only: true,
                }],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "vision_64".into(),
                kind: GraphKind::Vision,
                sampling_mode: SamplingMode::General,
                handle: 4,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 20 * MS,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                grammar_delivery: false,
                name: "vision_32".into(),
                kind: GraphKind::Vision,
                sampling_mode: SamplingMode::General,
                handle: 5,
                batch_capacity: 1,
                token_capacity: 32,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 10 * MS,
                output_bindings: vec![],
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
        ];
        let contract = PreparedContract {
            version: 3,
            vocabulary: 256,
            input_vocabulary: 256,
            vision,
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 16,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: vec![
                GraphContract {
                    graph: "encode_b1_512".into(),
                    kind: GraphOperation::DiffusionEncode,
                    inputs: vec![ValueBinding {
                        buffer: "vision_feature_slot".into(),
                        source: ValueSource::ImageFeatureSlot,
                        indexing: InputIndexing::Scalar,
                        value_offset: 0,
                        padding: -1,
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
                },
                GraphContract {
                    graph: "denoise_p1024_b1".into(),
                    kind: GraphOperation::DiffusionDenoise,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "decode_512x512".into(),
                    kind: GraphOperation::DiffusionDecode,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![OutputBinding {
                        buffer: "rgb_out_0".into(),
                        kind: OutputKind::ImageRgbU8,
                        rate_hz: 0,
                        default_variant: true,
                    }],
                },
                GraphContract {
                    graph: "vision_64".into(),
                    kind: GraphOperation::Vision,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "vision_32".into(),
                    kind: GraphOperation::Vision,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
            ],
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: vec![],
                position_dimensions: 3,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: None,
                speech: None,
            },
            core_parameters: vec![],
            iteration_bounds: Some(IterationBounds {
                default_steps: 2,
                min_steps: 1,
                max_steps: 16,
            }),
            audio_input: Default::default(),
        };
        let manifest = ExecutionManifest {
            grammar_delivery: None,
            abi_version: crate::execution::ABI_VERSION,
            device: 0,
            context: 1,
            max_active,
            completion_token_capacity: 1,
            input_frame_bytes: 4096,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![BufferDescriptor {
                name: "rgb_out_0".into(),
                address: 0x10_0000,
                nbytes: rgb_bytes,
                dtype: Dtype::Uint8,
                shape: vec![1, 512, 512, 3],
                strides: vec![rgb_bytes, 512 * 3, 3, 1],
            }],
            graphs: manifest_graphs,
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
            cache: None,
            engram: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            collectives: None,
            async_transfers: None,
        };
        let catalog = DiffusionCatalog::from_contract(&manifest, &contract).unwrap();
        assert!(catalog.supports_vision);
        // vision_graphs must be sorted ascending by patch capacity.
        assert_eq!(catalog.vision_graphs, vec![(4, 32), (3, 64)]);

        let mut text_graphs = Vec::new();
        for batch in [1usize, 2] {
            if batch > slots {
                continue;
            }
            for (kind, ns) in [
                (GraphKind::Init, MS),
                (GraphKind::Restore, MS),
                (GraphKind::Snapshot, MS),
                (GraphKind::Resume, 4 * MS),
                (GraphKind::Decode, 4 * MS),
            ] {
                text_graphs.push(GraphDescriptor {
                    grammar_delivery: false,
                    name: format!("{kind:?}_{batch}"),
                    kind,
                    batch_capacity: batch,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    confidence_width: 0,
                    draft_tokens: 0,
                    sampling_mode: SamplingMode::General,
                    estimated_duration_ns: ns,
                    handle: text_graphs.len() + 1,
                    input_bindings: Vec::new(),
                    tuned_bindings: Vec::new(),
                    output_bindings: Vec::new(),
                });
            }
        }
        text_graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "prefill_64".into(),
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            sampling_mode: SamplingMode::General,
            estimated_duration_ns: 12 * MS,
            handle: text_graphs.len() + 1,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });
        text_graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "vision_32".into(),
            kind: GraphKind::Vision,
            batch_capacity: 1,
            token_capacity: 32,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            sampling_mode: SamplingMode::General,
            estimated_duration_ns: 10 * MS,
            handle: text_graphs.len() + 1,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });
        text_graphs.push(GraphDescriptor {
            grammar_delivery: false,
            name: "vision_64".into(),
            kind: GraphKind::Vision,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            confidence_width: 0,
            draft_tokens: 0,
            sampling_mode: SamplingMode::General,
            estimated_duration_ns: 20 * MS,
            handle: text_graphs.len() + 1,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            output_bindings: Vec::new(),
        });

        let mut scheduler = RequestScheduler::new([7u8; 32], limits, capabilities)
            .unwrap()
            .with_diffusion(catalog.clone(), DiffusionPolicyConfig::default())
            .unwrap();
        scheduler.measured_graph_durations(&text_graphs).unwrap();
        scheduler.set_measured_diffusion_cost(catalog.encode_graphs[0].cost_key(), 80 * MS);
        scheduler.set_measured_diffusion_cost(catalog.denoise_graphs[0].cost_key(), 100 * MS);
        scheduler.set_measured_diffusion_cost(catalog.decode_graphs[0].cost_key(), 90 * MS);
        scheduler
    }

    #[test]
    fn diffusion_vision_encode_denoise_decode_lifecycle_and_early_slot_release() {
        let mut scheduler = omni_vision_scheduler(2, 1);
        let slots = scheduler.diffusion_catalog().unwrap().state_rows;
        assert!(scheduler.has_available_image_slot());

        let handle = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 32,
                total_steps: 2,
                vision_patches: vec![24, 48],
            })
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(handle).unwrap(), Some(0));
        assert!(!scheduler.has_available_image_slot());
        assert!(scheduler.diffusion_awaits_vision(handle));
        assert!(scheduler.plan_unified().is_none());

        // Image 0 (24 patches) selects vision_32 (graph_index 4).
        scheduler.diffusion_conditioned_inputs_ready(handle, true).unwrap();
        let UnifiedPlan::Diffusion(v0) = scheduler.plan_unified().unwrap() else {
            panic!("expected diffusion vision plan for image 0");
        };
        assert_eq!(v0.step.kind, GraphKind::Vision);
        assert_eq!(v0.step.graph_index, 4);
        assert_eq!(v0.step.lanes[0].step_index, 0);
        assert!(v0.step.requires_empty_queue && v0.step.blocks_following);
        scheduler.commit_diffusion(&v0, Fence(1)).unwrap();
        assert!(scheduler.is_diffusion_submission(Fence(1)));
        scheduler.diffusion_conditioned_inputs_ready(handle, false).unwrap();
        scheduler.advance_to(10 * MS).unwrap();
        let ev0 = scheduler
            .complete_diffusion(Fence(1), &diff_records(&v0.step, Fence(1), slots), gpu_timing(10 * MS, false))
            .unwrap();
        assert_eq!(ev0.len(), 1);
        assert!(!ev0[0].finished && !ev0[0].failed);
        assert_eq!(scheduler.diffusion_image_slot(handle).unwrap(), Some(0));
        assert!(scheduler.diffusion_awaits_vision(handle));

        // Image 1 (48 patches) selects vision_64 (graph_index 3).
        scheduler.diffusion_conditioned_inputs_ready(handle, true).unwrap();
        let UnifiedPlan::Diffusion(v1) = scheduler.plan_unified().unwrap() else {
            panic!("expected diffusion vision plan for image 1");
        };
        assert_eq!(v1.step.kind, GraphKind::Vision);
        assert_eq!(v1.step.graph_index, 3);
        assert_eq!(v1.step.lanes[0].step_index, 1);
        scheduler.commit_diffusion(&v1, Fence(2)).unwrap();
        scheduler.diffusion_conditioned_inputs_ready(handle, false).unwrap();
        scheduler.advance_to(30 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(2), &diff_records(&v1.step, Fence(2), slots), gpu_timing(20 * MS, false))
            .unwrap();
        assert!(!scheduler.diffusion_awaits_vision(handle));
        assert_eq!(scheduler.diffusion_image_slot(handle).unwrap(), Some(0));

        // Transitioned to DiffusionEncode; completing DiffusionEncode frees image_slot immediately.
        let UnifiedPlan::Diffusion(enc) = scheduler.plan_unified().unwrap() else {
            panic!("expected diffusion encode plan");
        };
        assert_eq!(enc.step.kind, GraphKind::DiffusionEncode);
        scheduler.commit_diffusion(&enc, Fence(3)).unwrap();
        scheduler.advance_to(110 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(3), &diff_records(&enc.step, Fence(3), slots), gpu_timing(80 * MS, false))
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(handle).unwrap(), None);
        assert!(
            scheduler.has_available_image_slot(),
            "image slot must be released immediately after DiffusionEncode completes"
        );

        // Complete remaining Denoise + Decode stages.
        let mut fence = 4u64;
        let mut now_ns = 110 * MS;
        while let Some(UnifiedPlan::Diffusion(plan)) = scheduler.plan_unified() {
            let f = Fence(fence);
            fence += 1;
            scheduler.commit_diffusion(&plan, f).unwrap();
            now_ns += 100 * MS;
            scheduler.advance_to(now_ns).unwrap();
            let evs = scheduler
                .complete_diffusion(f, &diff_records(&plan.step, f, slots), gpu_timing(100 * MS, false))
                .unwrap();
            if plan.step.kind == GraphKind::DiffusionDenoise {
                scheduler.published_diffusion_output(handle, f).unwrap();
            } else if plan.step.kind == GraphKind::DiffusionDecode {
                assert!(evs[0].finished && !evs[0].failed);
            }
        }
        assert_eq!(scheduler.diffusion_active_count(), 0);
    }

    #[test]
    fn concurrent_text_vision_and_diffusion_vision_share_image_slots_with_backpressure() {
        let mut scheduler = omni_vision_scheduler(4, 1);
        let slots = scheduler.diffusion_catalog().unwrap().state_rows;

        // Text request claims the sole image slot.
        let text_h = scheduler.admit(text_spec(16, 4)).unwrap();
        scheduler.set_vision_images(text_h, &[16]).unwrap();
        assert!(!scheduler.has_available_image_slot());

        // Vision-conditioned diffusion encounters Capacity backpressure while text holds the slot.
        let err = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: vec![16],
            })
            .unwrap_err();
        assert!(matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))));

        // Plain T2I diffusion still admits without needing an image slot.
        let t2i_h = scheduler.admit_diffusion(diff_spec(2)).unwrap();
        assert_eq!(scheduler.diffusion_image_slot(t2i_h).unwrap(), None);

        // Cancel idle text request -> image slot returns immediately -> diffusion vision admits.
        scheduler.cancel(text_h).unwrap();
        assert!(scheduler.has_available_image_slot());

        let edit_h = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: vec![16],
            })
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(edit_h).unwrap(), Some(0));
        assert!(!scheduler.has_available_image_slot());

        // Another text vision request sees Capacity while edit holds the slot.
        let text2 = scheduler.admit(text_spec(16, 4)).unwrap();
        let text_err = scheduler.set_vision_images(text2, &[16]).unwrap_err();
        assert!(matches!(text_err, crate::Error::Admission(crate::AdmissionError::Capacity(_))));

        // Drive edit through Vision + Encode; once Encode completes (while edit is in Denoise),
        // text2 can immediately claim the freed image slot!
        scheduler.cancel_diffusion(t2i_h);
        scheduler.diffusion_conditioned_inputs_ready(edit_h, true).unwrap();
        let UnifiedPlan::Diffusion(v_plan) = scheduler.plan_diffusion_at(0).map(UnifiedPlan::Diffusion).unwrap() else {
            unreachable!();
        };
        assert_eq!(v_plan.step.kind, GraphKind::Vision);
        scheduler.commit_diffusion(&v_plan, Fence(1)).unwrap();
        scheduler.diffusion_conditioned_inputs_ready(edit_h, false).unwrap();
        scheduler.advance_to(10 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(1), &diff_records(&v_plan.step, Fence(1), slots), gpu_timing(10 * MS, false))
            .unwrap();

        let enc_plan = scheduler.plan_diffusion_at(10 * MS).unwrap();
        assert_eq!(enc_plan.step.kind, GraphKind::DiffusionEncode);
        scheduler.commit_diffusion(&enc_plan, Fence(2)).unwrap();
        scheduler.advance_to(90 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(2), &diff_records(&enc_plan.step, Fence(2), slots), gpu_timing(80 * MS, false))
            .unwrap();

        assert!(scheduler.has_available_image_slot());
        scheduler.set_vision_images(text2, &[16]).unwrap();
        assert!(!scheduler.has_available_image_slot());
    }

    #[test]
    fn cancelled_diffusion_vision_frees_image_slot_only_after_fence_completion() {
        let mut scheduler = omni_vision_scheduler(2, 1);
        let slots = scheduler.diffusion_catalog().unwrap().state_rows;

        // 1. Cancel before any GPU submission frees image slot immediately.
        let h0 = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: vec![16],
            })
            .unwrap();
        assert!(!scheduler.has_available_image_slot());
        assert!(scheduler.cancel_diffusion(h0));
        assert!(scheduler.has_available_image_slot());

        // 2. Cancel during in-flight GraphKind::Vision holds image slot until fence completes.
        let h1 = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: vec![16],
            })
            .unwrap();
        scheduler.diffusion_conditioned_inputs_ready(h1, true).unwrap();
        let v_plan = scheduler.plan_diffusion_at(0).unwrap();
        assert_eq!(v_plan.step.kind, GraphKind::Vision);
        scheduler.commit_diffusion(&v_plan, Fence(1)).unwrap();
        assert!(scheduler.cancel_diffusion(h1));
        assert!(
            !scheduler.has_available_image_slot(),
            "in-flight vision cancellation must retain image slot until fence 1 completes"
        );
        scheduler.advance_to(10 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(1), &diff_records(&v_plan.step, Fence(1), slots), gpu_timing(10 * MS, false))
            .unwrap();
        assert!(scheduler.has_available_image_slot());

        // 3. Cancel during in-flight DiffusionEncode holds image slot until fence completes.
        let h2 = scheduler
            .admit_diffusion(DiffusionRequestSpec {
                resolution_index: 0,
                prompt_tokens: 16,
                total_steps: 2,
                vision_patches: vec![16],
            })
            .unwrap();
        scheduler.diffusion_conditioned_inputs_ready(h2, true).unwrap();
        let v_plan = scheduler.plan_diffusion_at(10 * MS).unwrap();
        scheduler.commit_diffusion(&v_plan, Fence(2)).unwrap();
        scheduler.diffusion_conditioned_inputs_ready(h2, false).unwrap();
        scheduler.advance_to(20 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(2), &diff_records(&v_plan.step, Fence(2), slots), gpu_timing(10 * MS, false))
            .unwrap();
        let enc_plan = scheduler.plan_diffusion_at(20 * MS).unwrap();
        assert_eq!(enc_plan.step.kind, GraphKind::DiffusionEncode);
        scheduler.commit_diffusion(&enc_plan, Fence(3)).unwrap();
        assert!(scheduler.cancel_diffusion(h2));
        assert!(
            !scheduler.has_available_image_slot(),
            "in-flight encode cancellation must retain image slot until fence 3 completes"
        );
        scheduler.advance_to(100 * MS).unwrap();
        scheduler
            .complete_diffusion(Fence(3), &diff_records(&enc_plan.step, Fence(3), slots), gpu_timing(80 * MS, false))
            .unwrap();
        assert!(scheduler.has_available_image_slot());
    }

    #[test]
    fn diffusion_only_scheduler_allocates_and_releases_vision_image_slots() {
        use crate::execution::{BufferDescriptor, Dtype, OutputReadback};
        use crate::model::{
            VisionCapabilities,
            contract::{
                CacheContract, FrontendContract, GraphContract, GraphOperation, InputIndexing,
                IterationBounds, OutputBinding, OutputKind, PreparedContract, ValueBinding,
                ValueSource,
            },
        };

        let rgb_bytes = 512 * 512 * 3;
        let manifest = ExecutionManifest {
            grammar_delivery: None,
            abi_version: crate::execution::ABI_VERSION,
            device: 0,
            context: 1,
            max_active: 2,
            completion_token_capacity: 1,
            input_frame_bytes: 4096,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![BufferDescriptor {
                name: "rgb_out_0".into(),
                address: 0x10_0000,
                nbytes: rgb_bytes,
                dtype: Dtype::Uint8,
                shape: vec![1, 512, 512, 3],
                strides: vec![rgb_bytes, 512 * 3, 3, 1],
            }],
            graphs: vec![
                GraphDescriptor {
                    grammar_delivery: false,
                    name: "encode_b1_512".into(),
                    kind: GraphKind::DiffusionEncode,
                    sampling_mode: SamplingMode::General,
                    handle: 1,
                    batch_capacity: 1,
                    token_capacity: 512,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![],
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
                GraphDescriptor {
                    grammar_delivery: false,
                    name: "denoise_p1024_b1".into(),
                    kind: GraphKind::DiffusionDenoise,
                    sampling_mode: SamplingMode::General,
                    handle: 2,
                    batch_capacity: 1,
                    token_capacity: 1024,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![],
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
                GraphDescriptor {
                    grammar_delivery: false,
                    name: "decode_512x512".into(),
                    kind: GraphKind::DiffusionDecode,
                    sampling_mode: SamplingMode::General,
                    handle: 3,
                    batch_capacity: 1,
                    token_capacity: 1024,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![OutputReadback {
                        buffer_name: "rgb_out_0".into(),
                        rank_zero_only: true,
                    }],
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
                GraphDescriptor {
                    grammar_delivery: false,
                    name: "vision_64".into(),
                    kind: GraphKind::Vision,
                    sampling_mode: SamplingMode::General,
                    handle: 4,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 0,
                    output_bindings: vec![],
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                },
            ],
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
            cache: None,
            engram: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            collectives: None,
            async_transfers: None,
        };
        let contract = PreparedContract {
            version: 3,
            vocabulary: 0,
            input_vocabulary: 1024,
            vision: VisionCapabilities {
                feature_slots: 1,
                features_per_request: 16,
                max_images: 2,
                patches_per_feature: 4,
                patch_capacities: vec![64],
                patch_features: 0,
            },
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
            },
            graphs: vec![
                GraphContract {
                    graph: "encode_b1_512".into(),
                    kind: GraphOperation::DiffusionEncode,
                    inputs: vec![ValueBinding {
                        buffer: "vision_slot".into(),
                        source: ValueSource::ImageFeatureSlot,
                        indexing: InputIndexing::Scalar,
                        value_offset: 0,
                        padding: -1,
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
                },
                GraphContract {
                    graph: "denoise_p1024_b1".into(),
                    kind: GraphOperation::DiffusionDenoise,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
                GraphContract {
                    graph: "decode_512x512".into(),
                    kind: GraphOperation::DiffusionDecode,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![OutputBinding {
                        buffer: "rgb_out_0".into(),
                        kind: OutputKind::ImageRgbU8,
                        rate_hz: 0,
                        default_variant: true,
                    }],
                },
                GraphContract {
                    graph: "vision_64".into(),
                    kind: GraphOperation::Vision,
                    inputs: vec![],
                    state: vec![],
                    state_rows_per_request: 1,
                    draft_cursor: None,
                    embedding_tables: vec![],
                    pending_token: None,
                    tuned_bindings: vec![],
                    outputs: vec![],
                },
            ],
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: vec![],
                position_dimensions: 3,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: None,
                speech: None,
            },
            core_parameters: vec![],
            iteration_bounds: Some(IterationBounds {
                default_steps: 2,
                min_steps: 1,
                max_steps: 16,
            }),
            audio_input: Default::default(),
        };

        let catalog = DiffusionCatalog::from_contract(&manifest, &contract).unwrap();
        assert!(catalog.supports_vision);
        assert_eq!(catalog.vision.feature_slots, 1);

        let mut scheduler = DiffusionScheduler::new(catalog, DiffusionPolicyConfig::default()).unwrap();
        let slots = scheduler.catalog().state_rows;
        assert!(scheduler.has_available_image_slot());

        let h0 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 32,
                    total_steps: 1,
                    vision_patches: vec![16],
                },
                0,
            )
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(h0).unwrap(), Some(0));
        assert!(!scheduler.has_available_image_slot());
        assert!(scheduler.diffusion_awaits_vision(h0));

        // Second vision edit fails with Capacity while feature_slot 0 is held, whereas T2I succeeds.
        let err = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 32,
                    total_steps: 1,
                    vision_patches: vec![16],
                },
                0,
            )
            .unwrap_err();
        assert!(matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))));
        let t2i = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 16,
                    total_steps: 1,
                    vision_patches: vec![],
                },
                0,
            )
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(t2i).unwrap(), None);
        assert!(scheduler.cancel(t2i));

        // Complete Vision -> DiffusionEncode and verify immediate image_slot release.
        scheduler.diffusion_conditioned_inputs_ready(h0, true).unwrap();
        let v_plan = scheduler.plan(0).unwrap();
        assert_eq!(v_plan.step.kind, GraphKind::Vision);
        scheduler.commit(&v_plan, Fence(1), 0).unwrap();
        scheduler.diffusion_conditioned_inputs_ready(h0, false).unwrap();
        scheduler
            .complete(Fence(1), &diff_records(&v_plan.step, Fence(1), slots), gpu_timing(5 * MS, false), 5 * MS)
            .unwrap();

        let enc_plan = scheduler.plan(5 * MS).unwrap();
        assert_eq!(enc_plan.step.kind, GraphKind::DiffusionEncode);
        scheduler.commit(&enc_plan, Fence(2), 5 * MS).unwrap();
        scheduler
            .complete(Fence(2), &diff_records(&enc_plan.step, Fence(2), slots), gpu_timing(10 * MS, false), 15 * MS)
            .unwrap();

        assert_eq!(scheduler.diffusion_image_slot(h0).unwrap(), None);
        assert!(scheduler.has_available_image_slot());

        // Second edit request can now claim image_slot 0 while h0 denoises.
        let h1 = scheduler
            .admit(
                DiffusionRequestSpec {
                    resolution_index: 0,
                    prompt_tokens: 16,
                    total_steps: 1,
                    vision_patches: vec![16],
                },
                15 * MS,
            )
            .unwrap();
        assert_eq!(scheduler.diffusion_image_slot(h1).unwrap(), Some(0));
    }
}
